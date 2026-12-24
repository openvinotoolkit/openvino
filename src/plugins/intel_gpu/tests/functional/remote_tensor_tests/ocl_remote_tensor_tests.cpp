// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>

#if !defined(_WIN32)
# include <fcntl.h>
# include <sys/mman.h>
# include <unistd.h>
#endif

#include "common_test_utils/data_utils.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/subgraph_builders/conv_pool_relu.hpp"
#include "common_test_utils/subgraph_builders/convert_transpose.hpp"
#include "common_test_utils/subgraph_builders/split_multi_conv_concat.hpp"
#include "openvino/core/preprocess/pre_post_process.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/reference/utils/coordinate_transform.hpp"
#include "openvino/runtime/intel_gpu/ocl/ocl.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "openvino/runtime/remote_tensor.hpp"
#include "openvino/util/memory.hpp"
#include "openvino/util/mmap_object.hpp"
#include "remote_tensor_tests/helpers.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"

class OVRemoteTensor_Test : public ov::test::TestsCommon {
protected:
    std::shared_ptr<ov::Model> fn_ptr;

    void SetUp() override {
        if (!supports_ocl_remote_context()) {
            GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
        }

        fn_ptr = ov::test::utils::make_split_multi_conv_concat();
    }
};

namespace {
using ::testing::HasSubstr;

std::vector<bool> ov_dynamic {true, false};
std::vector<bool> ov_with_auto_batching {true, false};
enum class RemoteTensorSharingType {
    USER_CL_TENSOR = 0,
    PLUGIN_CL_TENSOR = 1,
    USER_USM_HOST_TENSOR = 2,
    USER_USM_DEVICE_TENSOR = 3,
    PLUGIN_USM_HOST_TENSOR = 4,
    PLUGIN_USM_DEVICE_TENSOR = 5,
    PLUGIN_HOST_TENSOR = 6
};

std::ostream& operator<<(std::ostream& stream, RemoteTensorSharingType sharing_type) {
    switch (sharing_type) {
    case RemoteTensorSharingType::USER_CL_TENSOR:  stream << "USER_CL_TENSOR"; break;
    case RemoteTensorSharingType::PLUGIN_CL_TENSOR: stream << "PLUGIN_CL_TENSOR"; break;
    case RemoteTensorSharingType::USER_USM_HOST_TENSOR: stream << "USER_USM_HOST_TENSOR"; break;
    case RemoteTensorSharingType::USER_USM_DEVICE_TENSOR: stream << "USER_USM_DEVICE_TENSOR"; break;
    case RemoteTensorSharingType::PLUGIN_USM_HOST_TENSOR: stream << "PLUGIN_USM_HOST_TENSOR"; break;
    case RemoteTensorSharingType::PLUGIN_USM_DEVICE_TENSOR: stream << "PLUGIN_USM_DEVICE_TENSOR"; break;
    case RemoteTensorSharingType::PLUGIN_HOST_TENSOR: stream << "PLUGIN_HOST_TENSOR"; break;
    }

    return stream;
}
}  // namespace

class OVRemotePermuteOutput_Test : public ov::test::TestsCommon, public testing::WithParamInterface<bool> {
protected:
    void SetUp() override {
        if (!supports_ocl_remote_context()) {
            GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
        }
    }

    void* memory_handle(ov::Tensor tensor) {
        if (GetParam()) {
            auto usm_tensor = tensor.as<ov::intel_gpu::ocl::USMTensor>();
            return usm_tensor.get();
        }
        auto buffer_tensor = tensor.as<ov::intel_gpu::ocl::ClBufferTensor>();
        return buffer_tensor.get();
    }

    ov::CompiledModel compile_model(ov::Core& core, const ov::RemoteContext& context) {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, -1});
        auto producer = std::make_shared<ov::op::v0::Relu>(input);
        auto order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {0, 2, 1});
        auto permute = std::make_shared<ov::op::v1::Transpose>(producer, order);
        permute->set_friendly_name("permute");
        auto model = std::make_shared<ov::Model>(ov::OutputVector{permute}, ov::ParameterVector{input});
        return core.compile_model(model, context, {ov::hint::inference_precision(ov::element::f32)});
    }

    void infer_and_check(ov::InferRequest& request,
                         const ov::Shape& input_shape,
                         const std::vector<float>& input_values,
                         const std::vector<float>& expected) {
        SCOPED_TRACE(testing::PrintToString(input_shape));
        ov::Tensor input(ov::element::f32, input_shape);
        ASSERT_EQ(input.get_size(), input_values.size());
        std::copy(input_values.begin(), input_values.end(), input.data<float>());
        request.set_input_tensor(input);
        request.infer();
        auto output = request.get_output_tensor();
        EXPECT_EQ(output.get_shape(), (ov::Shape{input_shape[0], input_shape[2], input_shape[1]}));
        expect_values(output, expected);
        for (size_t index = 0; index < input_values.size(); ++index) {
            EXPECT_FLOAT_EQ(input.data<float>()[index], input_values[index]) << "Input index " << index;
        }
    }

    void expect_values(const ov::Tensor& tensor, const std::vector<float>& expected) {
        ov::Tensor actual(ov::element::f32, tensor.get_shape());
        tensor.copy_to(actual);
        ASSERT_EQ(actual.get_size(), expected.size());
        for (size_t index = 0; index < expected.size(); ++index) {
            EXPECT_FLOAT_EQ(actual.data<float>()[index], expected[index]) << "Output index " << index;
        }
    }
};

TEST_P(OVRemotePermuteOutput_Test, plugin_owned_output_grows_while_bound) {
    ov::Core core;
    auto context = core.get_default_context(ov::test::utils::DEVICE_GPU).as<ov::intel_gpu::ocl::ClContext>();
    OpenCL opencl(context);
    if (GetParam() && !opencl.supports_usm()) {
        GTEST_SKIP() << "USM is not supported";
    }
    auto compiled_model = compile_model(core, context);
    auto request = compiled_model.create_infer_request();
    auto output = GetParam() ? context.create_usm_host_tensor(ov::element::f32, {1, 3, 1})
                             : context.create_tensor(ov::element::f32, {1, 3, 1});
    request.set_output_tensor(output);
    infer_and_check(request, {1, 1, 3}, {1, 2, 3}, {1, 2, 3});

    const auto original_handle = memory_handle(output);
    output.set_shape({1, 3, 2});
    EXPECT_NE(memory_handle(output), original_handle);
    infer_and_check(request, {1, 2, 3}, {4, 5, 6, 7, 8, 9}, {4, 7, 5, 8, 6, 9});
    EXPECT_EQ(memory_handle(request.get_output_tensor()), memory_handle(output));

    output.set_shape({1, 6, 1});
    infer_and_check(request, {1, 1, 6}, {10, 11, 12, 13, 14, 15}, {10, 11, 12, 13, 14, 15});
    EXPECT_EQ(memory_handle(request.get_output_tensor()), memory_handle(output));
}

TEST_P(OVRemotePermuteOutput_Test, imported_output_reshapes_without_reallocation) {
    ov::Core core;
    auto context = core.get_default_context(ov::test::utils::DEVICE_GPU).as<ov::intel_gpu::ocl::ClContext>();
    OpenCL opencl(context);
    if (GetParam() && !opencl.supports_usm()) {
        GTEST_SKIP() << "USM is not supported";
    }
    const size_t bytes = 6 * sizeof(float);
    auto free_usm = [&opencl](void* memory) { opencl.free_mem(memory); };
    std::unique_ptr<void, decltype(free_usm)> usm(GetParam() ? opencl.allocate_usm_host_buffer(bytes) : nullptr, free_usm);
    cl::Buffer buffer;
    if (!GetParam()) {
        buffer = cl::Buffer(opencl._context, CL_MEM_READ_WRITE, bytes);
    }
    auto compiled_model = compile_model(core, context);
    auto request = compiled_model.create_infer_request();
    ov::RemoteTensor output;
    if (GetParam()) {
        output = context.create_tensor(ov::element::f32, {1, 6, 1}, usm.get());
    } else {
        output = context.create_tensor(ov::element::f32, {1, 6, 1}, buffer);
    }
    const auto original_handle = memory_handle(output);
    request.set_output_tensor(output);
    infer_and_check(request, {1, 1, 6}, {1, 2, 3, 4, 5, 6}, {1, 2, 3, 4, 5, 6});

    output.set_shape({1, 3, 2});
    infer_and_check(request, {1, 2, 3}, {7, 8, 9, 10, 11, 12}, {7, 10, 8, 11, 9, 12});
    EXPECT_EQ(memory_handle(output), original_handle);
    EXPECT_EQ(memory_handle(request.get_output_tensor()), original_handle);

    output.set_shape({1, 6, 1});
    const std::vector<float> retained_values{13, 14, 15, 16, 17, 18};
    infer_and_check(request, {1, 1, 6}, retained_values, retained_values);
    EXPECT_EQ(memory_handle(output), original_handle);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         OVRemotePermuteOutput_Test,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool>& info) {
                             return info.param ? "USMHost" : "OpenCLBuffer";
                         });

using RemoteTensorSharingTestOptionsParams = std::tuple<RemoteTensorSharingType, bool /*auto-batching*/, bool /*dynamic*/>;

class OVRemoteTensorInputBlob_Test : public OVRemoteTensor_Test,
        public testing::WithParamInterface<RemoteTensorSharingTestOptionsParams> {
protected:
    std::shared_ptr<ov::Model> fn_ptr;
    std::string deviceName;
    ov::AnyMap config;

public:
    void SetUp() override {
        if (!supports_ocl_remote_context()) {
            GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
        }
        deviceName = ov::test::utils::DEVICE_GPU;

        const auto& [sharing_type, with_auto_batching, is_dynamic] = this->GetParam();
        if (with_auto_batching) {
            config =
                    {ov::hint::performance_mode(ov::hint::PerformanceMode::THROUGHPUT),
                     // immediate timeout to avoid increasing the test time
                     ov::auto_batch_timeout(0)
                    };
        }
        fn_ptr = ov::test::behavior::getDefaultNGraphFunctionForTheDevice();
        if (is_dynamic) {
            std::map<size_t, ov::PartialShape> target_shape = {{0, ov::PartialShape::dynamic(4)}};
            fn_ptr->reshape(target_shape);
        }
    }
    static std::string getTestCaseName(const testing::TestParamInfo<RemoteTensorSharingTestOptionsParams>& obj) {
        const auto& [sharing_type, with_auto_batching, is_dynamic] = obj.param;

        std::ostringstream result;
        result << "OVRemoteTensorInputBlob_Test_";
        result << sharing_type;
        if (with_auto_batching)
            result << "_WITH_AUTO_BATCHING";
        if (is_dynamic)
            result << "_DYNAMIC";
        return result.str();
    }
};

TEST_P(OVRemoteTensorInputBlob_Test, smoke_cantCreateBlobWithInvalidSize) {
    const auto& [sharing_type, with_auto_batching, is_dynamic] = GetParam();
    if (with_auto_batching || is_dynamic)
        GTEST_SKIP();

    if (sharing_type == RemoteTensorSharingType::PLUGIN_CL_TENSOR ||
        sharing_type == RemoteTensorSharingType::PLUGIN_USM_HOST_TENSOR ||
        sharing_type == RemoteTensorSharingType::PLUGIN_USM_DEVICE_TENSOR ||
        sharing_type == RemoteTensorSharingType::PLUGIN_HOST_TENSOR)
        GTEST_SKIP();

    auto ie = ov::Core();
    auto cldnn_context = ie.get_default_context(deviceName).as<ov::intel_gpu::ocl::ClContext>();
    cl_context ctx = cldnn_context;
    auto ocl_instance = std::make_shared<OpenCL>(ctx);
    cl_int err;

    ov::Shape invalid_shape = {1, 20, 30, 40};

    auto imSize = ov::shape_size(ov::Shape({1, 2, 3, 4}));

    switch (sharing_type) {
        case RemoteTensorSharingType::USER_CL_TENSOR: {
            cl::Buffer shared_buffer(ocl_instance->_context, CL_MEM_READ_WRITE, imSize, NULL, &err);
            ASSERT_ANY_THROW(cldnn_context.create_tensor(ov::element::i8, invalid_shape, shared_buffer));
            break;
        }
        case RemoteTensorSharingType::USER_USM_DEVICE_TENSOR: {
            if (!ocl_instance->supports_usm())
                GTEST_SKIP();

            void* shared_buffer = ocl_instance->allocate_usm_device_buffer(imSize);
            ASSERT_ANY_THROW(cldnn_context.create_tensor(ov::element::i8, invalid_shape, shared_buffer));
            ocl_instance->free_mem(shared_buffer);
            break;
        }
        case RemoteTensorSharingType::USER_USM_HOST_TENSOR: {
            if (!ocl_instance->supports_usm())
                GTEST_SKIP();

            void* shared_buffer = ocl_instance->allocate_usm_host_buffer(imSize);
            ASSERT_ANY_THROW(cldnn_context.create_tensor(ov::element::i8, invalid_shape, shared_buffer));
            ocl_instance->free_mem(shared_buffer);
            break;
        }
        default: break;
    }
}

TEST_P(OVRemoteTensorInputBlob_Test, smoke_canInputRemoteTensor) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    auto ie = ov::Core();

    using namespace ov::preprocess;
    auto p = PrePostProcessor(fn_ptr);
    p.input().tensor().set_element_type(ov::element::i8);
    p.input().preprocess().convert_element_type(ov::element::f32);

    auto function = p.build();

    const auto& [sharing_type, with_auto_batching, is_dynamic] = GetParam();

    // auto-batching relies on availability of the lock() for the tensor (and the *USM_DEVICE is not lockable)
    if (with_auto_batching
            && (RemoteTensorSharingType::USER_USM_DEVICE_TENSOR == sharing_type
                    || RemoteTensorSharingType::PLUGIN_USM_DEVICE_TENSOR == sharing_type))
        GTEST_SKIP();

    auto exec_net = ie.compile_model(function, deviceName, config);
    ov::Shape input_shape{1, 2, 32, 32};

    // regular inference
    auto inf_req_regular = exec_net.create_infer_request();
    auto input = function->get_parameters().at(0);
    auto output = function->get_results().at(0);
    auto fakeImageData = ov::test::utils::create_and_fill_tensor(input->get_element_type(), input_shape);

    inf_req_regular.set_tensor(input, fakeImageData);

    inf_req_regular.infer();
    auto output_tensor_regular = inf_req_regular.get_tensor(output);

    // inference using remote tensor
    auto inf_req_shared = exec_net.create_infer_request();
    auto cldnn_context = exec_net.get_context().as<ov::intel_gpu::ocl::ClContext>();
    cl_context ctx = cldnn_context;
    auto ocl_instance = std::make_shared<OpenCL>(ctx);
    cl_int err;

    auto imSize = ov::shape_size(input_shape);

    switch (sharing_type) {
        case RemoteTensorSharingType::USER_CL_TENSOR: {
            cl::Buffer shared_buffer(ocl_instance->_context, CL_MEM_READ_WRITE, imSize, NULL, &err);
            {
                void* buffer = fakeImageData.data();
                ocl_instance->_queue.enqueueWriteBuffer(shared_buffer, true, 0, imSize, buffer);
            }

            auto cldnn_tensor = cldnn_context.create_tensor(input->get_element_type(), input_shape, shared_buffer);
            inf_req_shared.set_tensor(input, cldnn_tensor);
            inf_req_shared.infer();

            break;
        }
        case RemoteTensorSharingType::USER_USM_DEVICE_TENSOR: {
            if (!ocl_instance->supports_usm())
                GTEST_SKIP();

            void* shared_buffer = ocl_instance->allocate_usm_device_buffer(imSize);
            {
                void* buffer = fakeImageData.data();
                err = ocl_instance->memcpy(ocl_instance->_queue, shared_buffer, buffer, imSize, true, nullptr, nullptr);
                if (err != CL_SUCCESS)
                    FAIL() << "Failed to copy data from host buffer to USM device";
            }

            auto cldnn_tensor = cldnn_context.create_tensor(input->get_element_type(), input_shape, shared_buffer);
            inf_req_shared.set_tensor(input, cldnn_tensor);
            inf_req_shared.infer();

            ocl_instance->free_mem(shared_buffer);

            break;
        }
        case RemoteTensorSharingType::USER_USM_HOST_TENSOR: {
            if (!ocl_instance->supports_usm())
                GTEST_SKIP();

            void* shared_buffer = ocl_instance->allocate_usm_host_buffer(imSize);
            {
                void* buffer = fakeImageData.data();
                std::memcpy(shared_buffer, buffer, imSize);
            }

            auto cldnn_tensor = cldnn_context.create_tensor(input->get_element_type(), input_shape, shared_buffer);
            inf_req_shared.set_tensor(input, cldnn_tensor);
            inf_req_shared.infer();

            ocl_instance->free_mem(shared_buffer);

            break;
        }
        case RemoteTensorSharingType::PLUGIN_CL_TENSOR: {
            auto cldnn_tensor = cldnn_context.create_tensor(input->get_element_type(), input_shape);
            ASSERT_TRUE(cldnn_tensor.is<ov::intel_gpu::ocl::ClBufferTensor>());
            auto cl_tensor = cldnn_tensor.as<ov::intel_gpu::ocl::ClBufferTensor>();
            {
                cl::Buffer shared_buffer = cl_tensor;
                void* buffer = fakeImageData.data();
                ocl_instance->_queue.enqueueWriteBuffer(shared_buffer, true, 0, imSize, buffer);
            }
            inf_req_shared.set_tensor(input, cldnn_tensor);
            inf_req_shared.infer();
            break;
        }
        case RemoteTensorSharingType::PLUGIN_USM_HOST_TENSOR: {
            if (!ocl_instance->supports_usm())
                GTEST_SKIP();

            auto cldnn_tensor = cldnn_context.create_usm_host_tensor(input->get_element_type(), input_shape);
            ASSERT_TRUE(cldnn_tensor.is<ov::intel_gpu::ocl::USMTensor>());
            {
                auto cl_tensor = cldnn_tensor.as<ov::intel_gpu::ocl::USMTensor>();
                void* shared_buffer = cl_tensor.get();
                ASSERT_EQ(ocl_instance->get_allocation_type(shared_buffer), CL_MEM_TYPE_HOST_INTEL);
                void* buffer = fakeImageData.data();
                std::memcpy(shared_buffer, buffer, imSize);
            }

            inf_req_shared.set_tensor(input, cldnn_tensor);
            inf_req_shared.infer();

            break;
        }
        case RemoteTensorSharingType::PLUGIN_USM_DEVICE_TENSOR: {
            if (!ocl_instance->supports_usm())
                GTEST_SKIP();

            auto cldnn_tensor = cldnn_context.create_usm_device_tensor(input->get_element_type(), input_shape);
            ASSERT_TRUE(cldnn_tensor.is<ov::intel_gpu::ocl::USMTensor>());
            {
                auto cl_tensor = cldnn_tensor.as<ov::intel_gpu::ocl::USMTensor>();
                void* shared_buffer = cl_tensor.get();
                ASSERT_EQ(ocl_instance->get_allocation_type(shared_buffer), CL_MEM_TYPE_DEVICE_INTEL);
                void* buffer = fakeImageData.data();
                err = ocl_instance->memcpy(ocl_instance->_queue, shared_buffer, buffer, imSize, true, nullptr, nullptr);
                if (err != CL_SUCCESS)
                    FAIL() << "Failed to copy data from host buffer to USM device";
            }

            inf_req_shared.set_tensor(input, cldnn_tensor);
            inf_req_shared.infer();

            break;
        }
        case RemoteTensorSharingType::PLUGIN_HOST_TENSOR: {
            auto cldnn_tensor = cldnn_context.create_host_tensor(input->get_element_type(), input_shape);
            {
                OV_ASSERT_NO_THROW(cldnn_tensor.data());
                void* shared_buffer = cldnn_tensor.data();
                if (ocl_instance->supports_usm()) {
                    ASSERT_EQ(ocl_instance->get_allocation_type(shared_buffer), CL_MEM_TYPE_HOST_INTEL);
                }
                void* buffer = fakeImageData.data();
                std::memcpy(shared_buffer, buffer, imSize);
            }

            inf_req_shared.set_tensor(input, cldnn_tensor);
            inf_req_shared.infer();

            break;
        }
    }

    auto output_tensor_shared = inf_req_shared.get_tensor(output);

    // compare results
    {
        ASSERT_EQ(output->get_element_type(), ov::element::f32);
        ASSERT_EQ(output_tensor_regular.get_size(), output_tensor_shared.get_size());
        OV_ASSERT_NO_THROW(output_tensor_regular.data());
        OV_ASSERT_NO_THROW(output_tensor_shared.data());
        ov::test::utils::compare(output_tensor_regular, output_tensor_shared);
    }
}

TEST_P(OVRemoteTensorInputBlob_Test, smoke_canInputOutputRemoteTensor) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    auto ie = ov::Core();

    using namespace ov::preprocess;
    auto p = PrePostProcessor(fn_ptr);
    p.input().tensor().set_element_type(ov::element::i8);
    p.input().preprocess().convert_element_type(ov::element::f32);

    auto model = p.build();

    const auto& [sharing_type, with_auto_batching, is_dynamic] = GetParam();

    // auto-batching relies on availability of the lock() for the tensor (and the *USM_DEVICE is not lockable)
    if (with_auto_batching)
        GTEST_SKIP();

    auto compiled_model = ie.compile_model(model, deviceName, config);

    ov::Shape input_shape{1, 2, 32, 32};
    ov::Shape output_shape{1, 2, 32, 32};
    // regular inference
    auto inf_req_regular = compiled_model.create_infer_request();
    auto input = model->get_parameters().at(0);
    auto output = model->get_results().at(0);

    auto input_data = ov::test::utils::create_and_fill_tensor(input->get_element_type(), input_shape);

    inf_req_regular.set_tensor(input, input_data);

    inf_req_regular.infer();
    auto output_tensor_regular = inf_req_regular.get_tensor(output);

    // inference using remote tensor
    auto inf_req_shared = compiled_model.create_infer_request();
    auto gpu_context = compiled_model.get_context().as<ov::intel_gpu::ocl::ClContext>();
    cl_context ctx = gpu_context;
    auto ocl_instance = std::make_shared<OpenCL>(ctx);
    cl_int err;

    auto allocated_out_shape = output_shape;
    if (is_dynamic) {
        // In dynamic case we allocate more than required to check that out tensor is reshaped correctly
        allocated_out_shape[1]++;
    }

    auto in_size = ov::shape_size(input_shape);
    auto out_size = ov::shape_size(output_shape) * output->get_output_element_type(0).bitwidth() / 8;
    auto allocated_out_size = ov::shape_size(allocated_out_shape) * output->get_output_element_type(0).bitwidth() / 8;
    auto output_tensor_shared = ov::test::utils::create_and_fill_tensor(output->get_output_element_type(0), output_shape);

    switch (sharing_type) {
        case RemoteTensorSharingType::USER_CL_TENSOR: {
            cl::Buffer shared_input_buffer(ocl_instance->_context, CL_MEM_READ_WRITE, in_size, NULL, &err);
            cl::Buffer shared_output_buffer(ocl_instance->_context, CL_MEM_READ_WRITE, allocated_out_size, NULL, &err);
            {
                void* buffer = input_data.data();
                ocl_instance->_queue.enqueueWriteBuffer(shared_input_buffer, true, 0, in_size, buffer);
            }

            auto input_remote_tensor = gpu_context.create_tensor(input->get_element_type(), input_shape, shared_input_buffer);
            auto output_remote_tensor = gpu_context.create_tensor(output->get_output_element_type(0), allocated_out_shape, shared_output_buffer);
            inf_req_shared.set_tensor(input, input_remote_tensor);
            inf_req_shared.set_tensor(output, output_remote_tensor);
            inf_req_shared.infer();

            {
                void* buffer = output_tensor_shared.data();
                auto out_tensor = inf_req_shared.get_output_tensor();
                ASSERT_EQ(out_tensor.get_shape(), output_shape);
                ocl_instance->_queue.enqueueReadBuffer(shared_output_buffer, true, 0, out_size, buffer);
            }

            break;
        }
        case RemoteTensorSharingType::USER_USM_DEVICE_TENSOR: {
            if (!ocl_instance->supports_usm())
                GTEST_SKIP();

            void* shared_input_buffer = ocl_instance->allocate_usm_device_buffer(in_size);
            void* shared_output_buffer = ocl_instance->allocate_usm_device_buffer(allocated_out_size);
            {
                void* buffer = input_data.data();
                err = ocl_instance->memcpy(ocl_instance->_queue, shared_input_buffer, buffer, in_size, true, nullptr, nullptr);
                if (err != CL_SUCCESS)
                    FAIL() << "Failed to copy data from host buffer to USM device";
            }

            auto input_remote_tensor = gpu_context.create_tensor(input->get_element_type(), input_shape, shared_input_buffer);
            auto output_remote_tensor = gpu_context.create_tensor(output->get_output_element_type(0), allocated_out_shape, shared_output_buffer);
            inf_req_shared.set_tensor(input, input_remote_tensor);
            inf_req_shared.set_tensor(output, output_remote_tensor);
            inf_req_shared.infer();

            {
                void* buffer = output_tensor_shared.data();
                auto out_tensor = inf_req_shared.get_output_tensor();
                ASSERT_EQ(out_tensor.get_shape(), output_shape);
                err = ocl_instance->memcpy(ocl_instance->_queue, buffer, shared_output_buffer, out_size, true, nullptr, nullptr);
                if (err != CL_SUCCESS)
                    FAIL() << "Failed to copy data from USM device to host buffer";
            }


            ocl_instance->free_mem(shared_input_buffer);
            ocl_instance->free_mem(shared_output_buffer);

            break;
        }
        case RemoteTensorSharingType::USER_USM_HOST_TENSOR: {
            if (!ocl_instance->supports_usm())
                GTEST_SKIP();

            void* shared_input_buffer = ocl_instance->allocate_usm_host_buffer(in_size);
            void* shared_output_buffer = ocl_instance->allocate_usm_host_buffer(allocated_out_size);
            {
                void* buffer = input_data.data();
                std::memcpy(shared_input_buffer, buffer, in_size);
            }

            auto input_remote_tensor = gpu_context.create_tensor(input->get_element_type(), input_shape, shared_input_buffer);
            auto output_remote_tensor = gpu_context.create_tensor(output->get_output_element_type(0), allocated_out_shape, shared_output_buffer);
            inf_req_shared.set_tensor(input, input_remote_tensor);
            inf_req_shared.set_tensor(output, output_remote_tensor);
            inf_req_shared.infer();

            {
                void* buffer = output_tensor_shared.data();
                auto out_tensor = inf_req_shared.get_output_tensor();
                ASSERT_EQ(out_tensor.get_shape(), output_shape);
                err = ocl_instance->memcpy(ocl_instance->_queue, buffer, shared_output_buffer, out_size, true, nullptr, nullptr);
                if (err != CL_SUCCESS)
                    FAIL() << "Failed to copy data from USM host to host buffer";
            }

            ocl_instance->free_mem(shared_input_buffer);
            ocl_instance->free_mem(shared_output_buffer);

            break;
        }
        case RemoteTensorSharingType::PLUGIN_CL_TENSOR: {
            auto input_remote_tensor = gpu_context.create_tensor(input->get_element_type(), input_shape);
            auto output_remote_tensor = gpu_context.create_tensor(output->get_output_element_type(0), allocated_out_shape);
            ASSERT_TRUE(input_remote_tensor.is<ov::intel_gpu::ocl::ClBufferTensor>());
            auto cl_tensor = input_remote_tensor.as<ov::intel_gpu::ocl::ClBufferTensor>();
            {
                cl::Buffer shared_buffer = cl_tensor;
                void* buffer = input_data.data();
                ocl_instance->_queue.enqueueWriteBuffer(shared_buffer, true, 0, in_size, buffer);
            }
            inf_req_shared.set_tensor(input, input_remote_tensor);
            inf_req_shared.set_tensor(output, output_remote_tensor);
            inf_req_shared.infer();

            {
                auto out_cl_tensor = output_remote_tensor.as<ov::intel_gpu::ocl::ClBufferTensor>();

                void* buffer = output_tensor_shared.data();
                auto out_tensor = inf_req_shared.get_output_tensor();
                ASSERT_EQ(out_tensor.get_shape(), output_shape);
                ocl_instance->_queue.enqueueReadBuffer(out_cl_tensor, true, 0, out_size, buffer);
            }

            break;
        }
        case RemoteTensorSharingType::PLUGIN_USM_HOST_TENSOR: {
            if (!ocl_instance->supports_usm())
                GTEST_SKIP();

            auto input_remote_tensor = gpu_context.create_usm_host_tensor(input->get_element_type(), input_shape);
            auto output_remote_tensor = gpu_context.create_usm_host_tensor(output->get_output_element_type(0), allocated_out_shape);
            ASSERT_TRUE(input_remote_tensor.is<ov::intel_gpu::ocl::USMTensor>());
            {
                auto cl_tensor = input_remote_tensor.as<ov::intel_gpu::ocl::USMTensor>();
                void* shared_buffer = cl_tensor.get();
                ASSERT_EQ(ocl_instance->get_allocation_type(shared_buffer), CL_MEM_TYPE_HOST_INTEL);
                void* buffer = input_data.data();
                std::memcpy(shared_buffer, buffer, in_size);
            }

            inf_req_shared.set_tensor(input, input_remote_tensor);
            inf_req_shared.set_tensor(output, output_remote_tensor);
            inf_req_shared.infer();

            {
                void* buffer = output_tensor_shared.data();
                auto out_tensor = inf_req_shared.get_output_tensor();
                auto cl_tensor = out_tensor.as<ov::intel_gpu::ocl::USMTensor>();
                void* shared_output_buffer = cl_tensor.get();
                ASSERT_EQ(ocl_instance->get_allocation_type(shared_output_buffer), CL_MEM_TYPE_HOST_INTEL);
                ASSERT_EQ(out_tensor.get_shape(), output_shape);
                std::memcpy(buffer, shared_output_buffer, out_size);
            }

            break;
        }
        case RemoteTensorSharingType::PLUGIN_USM_DEVICE_TENSOR: {
            if (!ocl_instance->supports_usm())
                GTEST_SKIP();

            auto input_remote_tensor = gpu_context.create_usm_device_tensor(input->get_element_type(), input_shape);
            auto output_remote_tensor = gpu_context.create_usm_device_tensor(output->get_output_element_type(0), allocated_out_shape);
            ASSERT_TRUE(input_remote_tensor.is<ov::intel_gpu::ocl::USMTensor>());
            {
                auto cl_tensor = input_remote_tensor.as<ov::intel_gpu::ocl::USMTensor>();
                void* shared_buffer = cl_tensor.get();
                ASSERT_EQ(ocl_instance->get_allocation_type(shared_buffer), CL_MEM_TYPE_DEVICE_INTEL);
                void* buffer = input_data.data();
                err = ocl_instance->memcpy(ocl_instance->_queue, shared_buffer, buffer, in_size, true, nullptr, nullptr);
                if (err != CL_SUCCESS)
                    FAIL() << "Failed to copy data from host buffer to USM device";
            }

            inf_req_shared.set_tensor(input, input_remote_tensor);
            inf_req_shared.set_tensor(output, output_remote_tensor);
            inf_req_shared.infer();

            {
                auto cl_tensor = output_remote_tensor.as<ov::intel_gpu::ocl::USMTensor>();
                void* shared_output_buffer = cl_tensor.get();

                void* buffer = output_tensor_shared.data();
                auto out_tensor = inf_req_shared.get_output_tensor();
                ASSERT_EQ(out_tensor.get_shape(), output_shape);
                err = ocl_instance->memcpy(ocl_instance->_queue, buffer, shared_output_buffer, out_size, true, nullptr, nullptr);
            }

            break;
        }
        case RemoteTensorSharingType::PLUGIN_HOST_TENSOR: {
            auto input_tensor = gpu_context.create_host_tensor(input->get_element_type(), input_shape);
            auto output_tensor = gpu_context.create_host_tensor(output->get_output_element_type(0), allocated_out_shape);
            {
                OV_ASSERT_NO_THROW(input_tensor.data());
                void* shared_buffer = input_tensor.data();
                if (ocl_instance->supports_usm()) {
                    ASSERT_EQ(ocl_instance->get_allocation_type(shared_buffer), CL_MEM_TYPE_HOST_INTEL);
                }
                void* buffer = input_data.data();
                std::memcpy(shared_buffer, buffer, in_size);
            }

            inf_req_shared.set_tensor(input, input_tensor);
            inf_req_shared.set_tensor(output, output_tensor);
            inf_req_shared.infer();

            {
                void* buffer = output_tensor_shared.data();
                auto out_tensor = inf_req_shared.get_output_tensor();
                ASSERT_EQ(out_tensor.get_shape(), output_shape);
                err = ocl_instance->memcpy(ocl_instance->_queue, buffer, output_tensor.data(), out_size, true, nullptr, nullptr);
            }
            break;
        }
    }

    // compare results
    {
        ASSERT_EQ(output->get_element_type(), ov::element::f32);
        ASSERT_EQ(output_tensor_regular.get_size(), output_tensor_shared.get_size());
        OV_ASSERT_NO_THROW(output_tensor_regular.data());
        OV_ASSERT_NO_THROW(output_tensor_shared.data());
        ov::test::utils::compare(output_tensor_regular, output_tensor_shared);
    }
}

INSTANTIATE_TEST_SUITE_P(
    smoke_GPU,
    OVRemoteTensorInputBlob_Test,
    ::testing::Combine(
        ::testing::ValuesIn(std::vector<RemoteTensorSharingType>{RemoteTensorSharingType::USER_CL_TENSOR,
                                                                 RemoteTensorSharingType::PLUGIN_CL_TENSOR,
                                                                 RemoteTensorSharingType::USER_USM_HOST_TENSOR,
                                                                 RemoteTensorSharingType::USER_USM_DEVICE_TENSOR,
                                                                 RemoteTensorSharingType::PLUGIN_USM_HOST_TENSOR,
                                                                 RemoteTensorSharingType::PLUGIN_USM_DEVICE_TENSOR,
                                                                 RemoteTensorSharingType::PLUGIN_HOST_TENSOR}),
        ::testing::ValuesIn(ov_with_auto_batching),
        ::testing::ValuesIn(ov_dynamic)),
        OVRemoteTensorInputBlob_Test::getTestCaseName);

namespace {
uint64_t used_memory(ov::Core& core, const std::string& type) {
    const auto statistics = core.get_property(ov::test::utils::DEVICE_GPU, ov::intel_gpu::memory_statistics);
    const auto it = statistics.find(type);
    return it == statistics.end() ? uint64_t{0} : it->second;
}

// Infers a USM host input of [rows, cols] two times and reports the growth of the device memory
void run_usm_host_input(size_t rows, uint64_t& device_memory_growth, size_t& input_bytes) {
    constexpr size_t cols = 8;
    ov::Core core;
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{rows, cols});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto reduce = std::make_shared<ov::op::v1::ReduceMax>(param, axis, false);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{reduce}, ov::ParameterVector{param});

    auto context = core.get_default_context(ov::test::utils::DEVICE_GPU).as<ov::intel_gpu::ocl::ClContext>();
    auto compiled_model = core.compile_model(model, context, ov::hint::inference_precision(ov::element::f32));
    auto infer_request = compiled_model.create_infer_request();

    const auto used_host_before = used_memory(core, "usm_host");
    auto input_tensor = context.create_host_tensor(ov::element::f32, ov::Shape{rows, cols});
    input_bytes = input_tensor.get_byte_size();
    if (used_memory(core, "usm_host") == used_host_before) {
        GTEST_SKIP() << "The context does not give USM host tensors";
    }

    const auto used_before = used_memory(core, "usm_device");
    // The second iteration makes sure that each inference reads the new data.
    for (size_t iteration = 0; iteration < 2; ++iteration) {
        auto* input = input_tensor.data<float>();
        for (size_t i = 0; i < rows * cols; ++i) {
            input[i] = static_cast<float>(i % cols + iteration);
        }
        infer_request.set_input_tensor(input_tensor);
        infer_request.infer();

        const auto output = infer_request.get_output_tensor();
        const auto* result = output.data<const float>();
        for (size_t i = 0; i < rows; ++i) {
            ASSERT_EQ(result[i], static_cast<float>(cols - 1 + iteration)) << "at index " << i;
        }
    }
    device_memory_growth = used_memory(core, "usm_device") - used_before;
}

bool skip_without_discrete_gpu(std::string& reason) {
    if (!supports_ocl_remote_context()) {
        reason = "OpenCL remote context requires OCL runtime or ZE with LEO support";
        return true;
    }
    ov::Core core;
    if (core.get_property(ov::test::utils::DEVICE_GPU, ov::device::type) != ov::device::Type::DISCRETE) {
        reason = "An integrated GPU shares USM host inputs";
        return true;
    }
    return false;
}
}  // namespace

TEST(OVRemoteTensorTests, smoke_usmHostInputIsCopiedToDeviceMemoryOnDiscreteGpu) {
    std::string reason;
    if (skip_without_discrete_gpu(reason)) {
        GTEST_SKIP() << reason;
    }
    // The output is larger than 4 MB. Thus, USM host is not permitted for the tensors of an infer request on any discrete GPU.
    uint64_t growth = 0;
    size_t input_bytes = 0;
    run_usm_host_input(2 * 1024 * 1024, growth, input_bytes);
    if (!IsSkipped()) {
        EXPECT_GE(growth, input_bytes);
    }
}

TEST(OVRemoteTensorTests, smoke_usmHostInputOfSmallOutputModelFollowsDeviceGeneration) {
    std::string reason;
    if (skip_without_discrete_gpu(reason)) {
        GTEST_SKIP() << reason;
    }
    // Below 4 MB of output, only discrete GPUs from Xe2 on do not permit USM host.
    ov::Core core;
    const auto arch = core.get_property(ov::test::utils::DEVICE_GPU, ov::device::architecture);
    const std::string version_tag = "arch=v";
    const auto version_pos = arch.find(version_tag);
    if (version_pos == std::string::npos) {
        GTEST_SKIP() << "Unknown graphics version: " << arch;
    }
    const bool xe2_or_newer = std::stoi(arch.substr(version_pos + version_tag.size())) >= 20;

    uint64_t growth = 0;
    size_t input_bytes = 0;
    run_usm_host_input(64 * 1024, growth, input_bytes);
    if (IsSkipped()) {
        return;
    }
    if (xe2_or_newer) {
        EXPECT_GE(growth, input_bytes) << arch;
    } else {
        EXPECT_LT(growth, input_bytes) << arch;
    }
}

TEST(OVRemoteTensorTests, smoke_batchedHostInputsSurviveTheUploadToDeviceMemory) {
    std::string reason;
    if (skip_without_discrete_gpu(reason)) {
        GTEST_SKIP() << reason;
    }
    // The plugin merges the batch into a host tensor of its own. The output is larger than 4 MB, so the plugin copies it.
    constexpr size_t batch = 2;
    constexpr size_t features = 2 * 1024 * 1024;
    ov::Core core;
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{batch, features});
    param->set_layout("N...");
    auto relu = std::make_shared<ov::op::v0::Relu>(param);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{relu}, ov::ParameterVector{param});
    auto compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU, ov::hint::inference_precision(ov::element::f32));
    auto infer_request = compiled_model.create_infer_request();

    std::vector<ov::Tensor> inputs;
    for (size_t b = 0; b < batch; ++b) {
        inputs.emplace_back(ov::element::f32, ov::Shape{1, features});
    }
    for (size_t iteration = 0; iteration < 3; ++iteration) {
        for (size_t b = 0; b < batch; ++b) {
            auto* input = inputs[b].data<float>();
            for (size_t i = 0; i < features; ++i) {
                input[i] = static_cast<float>((i + b + iteration) % 97);
            }
        }
        infer_request.set_input_tensors(inputs);
        infer_request.infer();

        const auto output = infer_request.get_output_tensor();
        const auto* result = output.data<const float>();
        for (size_t b = 0; b < batch; ++b) {
            for (size_t i = 0; i < features; ++i) {
                ASSERT_EQ(result[b * features + i], static_cast<float>((i + b + iteration) % 97)) << "batch " << b << ", index " << i;
            }
        }
    }
}

TEST(OVRemoteTensorTests, smoke_cpuVaTensorParamsRoundTrip) {
    if (!supports_ocl_remote_context()) {
        GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
    }
    ov::Core core;
    auto context = core.get_default_context(ov::test::utils::DEVICE_GPU);

    // CPU_VA memory has to be cacheline aligned and its size a multiple of the cacheline, page alignment satisfies both
    const auto page_size = static_cast<size_t>(ov::util::get_system_page_size());
    ASSERT_GT(page_size, 0u);
    const ov::Shape shape{page_size / sizeof(float)};
    const size_t element_count = ov::shape_size(shape);
    const size_t byte_size = element_count * sizeof(float);

    void* ptr = ov::util::aligned_alloc(byte_size, page_size);
    ASSERT_NE(ptr, nullptr);
    auto* data = static_cast<float*>(ptr);
    for (size_t i = 0; i < element_count; ++i) {
        data[i] = static_cast<float>(i);
    }

    {
        const ov::AnyMap params{{ov::intel_gpu::shared_mem_type.name(), ov::intel_gpu::SharedMemType::CPU_VA},
                                {ov::intel_gpu::cpu_va.name(), static_cast<ov::intel_gpu::gpu_handle_param>(ptr)},
                                {ov::intel_gpu::cpu_va_size.name(), static_cast<int64_t>(byte_size)},
                                {ov::intel_gpu::cpu_va_access.name(), ov::intel_gpu::AccessMode::READ}};
        auto tensor = context.create_tensor(ov::element::f32, shape, params);

        // get_params() must expose everything create_tensor() needs to wrap the same memory again:
        // not only the address, but also the buffer size (mandatory for create_tensor) and the access mode.
        const auto reported = tensor.get_params();
        ASSERT_EQ(reported.count(ov::intel_gpu::cpu_va.name()), 1u);
        ASSERT_EQ(reported.count(ov::intel_gpu::cpu_va_size.name()), 1u);
        ASSERT_EQ(reported.count(ov::intel_gpu::cpu_va_access.name()), 1u);
        EXPECT_EQ(reported.at(ov::intel_gpu::cpu_va.name()).as<ov::intel_gpu::gpu_handle_param>(), ptr);
        EXPECT_EQ(reported.at(ov::intel_gpu::cpu_va_size.name()).as<int64_t>(), static_cast<int64_t>(byte_size));
        EXPECT_EQ(reported.at(ov::intel_gpu::cpu_va_access.name()).as<ov::intel_gpu::AccessMode>(),
                  ov::intel_gpu::AccessMode::READ);

        auto alias = context.create_tensor(ov::element::f32, shape, reported);
        ov::Tensor host(ov::element::f32, shape);
        alias.copy_to(host);
        const auto* host_data = host.data<float>();
        for (size_t i = 0; i < element_count; ++i) {
            ASSERT_FLOAT_EQ(host_data[i], static_cast<float>(i)) << "Mismatch at index " << i;
        }
    }

    ov::util::aligned_free(ptr);
}

TEST(OVRemoteTensorTests, smoke_cpuVaTensorDerivedSizeRoundTripReusesBuffer) {
    if (!supports_ocl_remote_context()) {
        GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
    }
    ov::Core core;
    auto context = core.get_default_context(ov::test::utils::DEVICE_GPU);

    const auto page_size = static_cast<size_t>(ov::util::get_system_page_size());
    ASSERT_GT(page_size, 0u);
    const ov::Shape shape{page_size / sizeof(float)};

    void* ptr = ov::util::aligned_alloc(page_size, page_size);
    ASSERT_NE(ptr, nullptr);

    {
        // Size -1 means "derive from the tensor shape"; the access mode is left at its READ_WRITE default
        const ov::AnyMap params{{ov::intel_gpu::shared_mem_type.name(), ov::intel_gpu::SharedMemType::CPU_VA},
                                {ov::intel_gpu::cpu_va.name(), static_cast<ov::intel_gpu::gpu_handle_param>(ptr)},
                                {ov::intel_gpu::cpu_va_size.name(), static_cast<int64_t>(-1)}};
        auto tensor = context.create_tensor(ov::element::f32, shape, params);

        const auto reported = tensor.get_params();
        EXPECT_EQ(reported.at(ov::intel_gpu::cpu_va_size.name()).as<int64_t>(), static_cast<int64_t>(page_size));
        EXPECT_EQ(reported.at(ov::intel_gpu::cpu_va_access.name()).as<ov::intel_gpu::AccessMode>(), ov::intel_gpu::AccessMode::READ_WRITE);

        // Wrapping the same memory again with the reported (explicit) size must reuse the already imported buffer
        // instead of importing the same host memory into a second buffer.
        auto alias = context.create_tensor(ov::element::f32, shape, reported);
        EXPECT_EQ(alias.get_params().at(ov::intel_gpu::mem_handle.name()).as<ov::intel_gpu::gpu_handle_param>(),
                  reported.at(ov::intel_gpu::mem_handle.name()).as<ov::intel_gpu::gpu_handle_param>());
    }

    ov::util::aligned_free(ptr);
}

TEST(OVRemoteTensorTests, smoke_cpuVaTensorEmptyShapeReportsImportedSize) {
    if (!supports_ocl_remote_context()) {
        GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
    }
    ov::Core core;
    auto context = core.get_default_context(ov::test::utils::DEVICE_GPU);

    const auto page_size = static_cast<size_t>(ov::util::get_system_page_size());
    ASSERT_GT(page_size, 0u);
    // An empty tensor imports its memory as if the zero dimension were 1, i.e. page_size bytes here
    const ov::Shape shape{0, page_size / sizeof(float)};

    void* ptr = ov::util::aligned_alloc(page_size, page_size);
    ASSERT_NE(ptr, nullptr);

    {
        const ov::AnyMap params{{ov::intel_gpu::shared_mem_type.name(), ov::intel_gpu::SharedMemType::CPU_VA},
                                {ov::intel_gpu::cpu_va.name(), static_cast<ov::intel_gpu::gpu_handle_param>(ptr)},
                                {ov::intel_gpu::cpu_va_size.name(), static_cast<int64_t>(-1)}};
        auto first = context.create_tensor(ov::element::f32, shape, params);
        // The second tensor is served from the memory cache and must report the same imported size
        auto second = context.create_tensor(ov::element::f32, shape, params);
        for (const auto& tensor : {first, second}) {
            EXPECT_EQ(tensor.get_params().at(ov::intel_gpu::cpu_va_size.name()).as<int64_t>(), static_cast<int64_t>(page_size));
        }

        // The reported parameters must be usable to wrap the memory again
        ov::RemoteTensor alias;
        OV_ASSERT_NO_THROW(alias = context.create_tensor(ov::element::f32, shape, second.get_params()));
        EXPECT_EQ(alias.get_params().at(ov::intel_gpu::mem_handle.name()).as<ov::intel_gpu::gpu_handle_param>(),
                  first.get_params().at(ov::intel_gpu::mem_handle.name()).as<ov::intel_gpu::gpu_handle_param>());
    }

    ov::util::aligned_free(ptr);
}

TEST(OVRemoteTensorTests, smoke_MixedTensorTypes) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    if (!supports_ocl_remote_context()) {
        GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
    }
    auto core = ov::Core();
    auto model = ov::test::behavior::getDefaultNGraphFunctionForTheDevice();
    std::map<size_t, ov::PartialShape> dynamic_shape = {{0, ov::PartialShape::dynamic(4)}};
    model->reshape(dynamic_shape);

    auto dynamic_compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU);

    auto input = model->get_parameters().at(0);
    auto output = model->get_results().at(0);

    auto gpu_context = dynamic_compiled_model.get_context().as<ov::intel_gpu::ocl::ClContext>();
    cl_context ctx = gpu_context;
    auto ocl_instance = std::make_shared<OpenCL>(ctx);

    ov::Shape output_shape_allocated{1, 3, 32, 32};
    auto user_output_tensor = gpu_context.create_tensor(output->get_element_type(), output_shape_allocated);
    ov::Tensor output_tensor_copy_0(output->get_element_type(), output_shape_allocated);
    ov::Tensor output_tensor_copy_1(output->get_element_type(), output_shape_allocated);

    {
        auto infer_request = dynamic_compiled_model.create_infer_request();
        {
            // Run infer request with user's input & output tensor
            // Output tensor size is larger than required
            ov::Shape input_shape{1, 2, 32, 32};
            auto input_tensor = gpu_context.create_tensor(input->get_element_type(), input_shape);
            ov::Shape output_shape_actual{1, 2, 32, 32};

            infer_request.set_tensor(input, input_tensor);
            infer_request.set_tensor(output, user_output_tensor);
            infer_request.infer();
            auto output_tensor = infer_request.get_tensor(output);

            ASSERT_TRUE(output_tensor.is<ov::intel_gpu::ocl::ClBufferTensor>());
            ASSERT_TRUE(user_output_tensor.is<ov::intel_gpu::ocl::ClBufferTensor>());
            auto t1 = output_tensor.as<ov::intel_gpu::ocl::ClBufferTensor>();
            auto t2 = user_output_tensor.as<ov::intel_gpu::ocl::ClBufferTensor>();

            ASSERT_EQ(t1.get(), t2.get());
            ASSERT_EQ(output_tensor.get_shape(), output_shape_actual);
        }

        {
            // Keep same output, but use larger input
            // In that case user tensor is not enough to store the result and set shape will be called on the user
            // tensor
            ov::Shape input_shape{1, 4, 32, 32};
            ov::Shape output_shape_actual{1, 4, 32, 32};
            auto input_tensor = gpu_context.create_tensor(input->get_element_type(), input_shape);

            infer_request.set_tensor(input, input_tensor);
            OV_ASSERT_NO_THROW(infer_request.infer());

            ASSERT_EQ(infer_request.get_output_tensor().get_shape(), output_shape_actual);
        }

        {
            // Now try to increase buffer size comparing to the 1st run
            // User output buffer is supposed to be the same
            ov::Shape input_shape{1, 3, 32, 32};
            ov::Shape output_shape_actual{1, 3, 32, 32};
            auto input_tensor_1 = gpu_context.create_tensor(input->get_element_type(), input_shape);
            auto data = ov::test::utils::create_and_fill_tensor(input->get_element_type(), input_shape);
            ASSERT_TRUE(input_tensor_1.is<ov::intel_gpu::ocl::ClBufferTensor>());
            auto cl_tensor = input_tensor_1.as<ov::intel_gpu::ocl::ClBufferTensor>();
            cl::Buffer shared_buffer = cl_tensor;
            void* buffer = data.data();
            ocl_instance->_queue.enqueueWriteBuffer(shared_buffer, true, 0, ov::shape_size(input_shape) * data.get_element_type().size(), buffer);

            infer_request.set_tensor(input, input_tensor_1);
            infer_request.infer();
            auto output_tensor = infer_request.get_tensor(output);
            ASSERT_TRUE(output_tensor.is<ov::intel_gpu::ocl::ClBufferTensor>());
            ASSERT_TRUE(user_output_tensor.is<ov::intel_gpu::ocl::ClBufferTensor>());
            auto t1 = output_tensor.as<ov::intel_gpu::ocl::ClBufferTensor>();
            auto t2 = user_output_tensor.as<ov::intel_gpu::ocl::ClBufferTensor>();

            // inference result of this iteration is stored to output_tensor_copy_0 for further values check
            ocl_instance->_queue.enqueueReadBuffer(t2, true, 0, user_output_tensor.get_byte_size(), output_tensor_copy_0.data());
            ASSERT_EQ(t1.get(), t2.get());
            ASSERT_EQ(output_tensor.get_shape(), output_shape_actual);
        }
    }

    {
        auto infer_request = dynamic_compiled_model.create_infer_request();
        ov::Shape input_shape_0{1, 2, 32, 32};
        ov::Shape output_shape_actual_0{1, 2, 32, 32};
        auto input_tensor_0 = gpu_context.create_tensor(input->get_element_type(), input_shape_0);
        auto data = ov::test::utils::create_and_fill_tensor(input->get_element_type(), input_shape_0);
        ASSERT_TRUE(input_tensor_0.is<ov::intel_gpu::ocl::ClBufferTensor>());
        auto cl_tensor = input_tensor_0.as<ov::intel_gpu::ocl::ClBufferTensor>();
        cl::Buffer shared_buffer = cl_tensor;
        void* buffer = data.data();
        ocl_instance->_queue.enqueueWriteBuffer(shared_buffer, true, 0, ov::shape_size(input_shape_0) * data.get_element_type().size(), buffer);

        infer_request.set_tensor(input, input_tensor_0);
        infer_request.infer();

        auto output_tensor = infer_request.get_tensor(output);

        ASSERT_FALSE(output_tensor.is<ov::RemoteTensor>());
        ASSERT_EQ(output_tensor.get_shape(), output_shape_actual_0);
    }

    // Finally, check that last result stored in user output tensor is not corrupted when we run after one more iteration with another output buffer
    ASSERT_TRUE(user_output_tensor.is<ov::intel_gpu::ocl::ClBufferTensor>());
    auto t2 = user_output_tensor.as<ov::intel_gpu::ocl::ClBufferTensor>();
    ocl_instance->_queue.enqueueReadBuffer(t2, true, 0, user_output_tensor.get_byte_size(), output_tensor_copy_1.data());

    for (size_t i = 0; i < output_tensor_copy_0.get_size(); i++) {
        ASSERT_EQ(output_tensor_copy_0.data<float>()[i], output_tensor_copy_1.data<float>()[i]) << " i = " << i;
    }
}

class OVRemoteTensor_TestsWithContext : public OVRemoteTensor_Test, public testing::WithParamInterface<bool> {
protected:
    std::shared_ptr<ov::Model> fn_ptr;
    std::string deviceName;
    ov::AnyMap config;

public:
    void SetUp() override {
        if (!supports_ocl_remote_context()) {
            GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
        }
        fn_ptr = ov::test::utils::make_split_multi_conv_concat();
        deviceName = ov::test::utils::DEVICE_GPU;
        auto with_auto_batching = this->GetParam();
        if (with_auto_batching) {
            config =
                    {ov::hint::performance_mode(ov::hint::PerformanceMode::THROUGHPUT),
                            // immediate timeout to avoid increasing the test time
                     ov::auto_batch_timeout(0)
                    };
        }
        fn_ptr = ov::test::behavior::getDefaultNGraphFunctionForTheDevice();
    }
    static std::string getTestCaseName(const testing::TestParamInfo<bool>& obj) {
        auto with_auto_batch = obj.param;
        return std::string("RemoteTensor_Test") + (with_auto_batch ? "_WITH_AUTO_BATCHING": "");
    }

    void run_smoke_canInferOnUserContext(bool is_caching_test) {
        auto ie = ov::Core();

        std::string cacheDirName;
        if (is_caching_test) {
            auto with_auto_batch = this->GetParam();
            cacheDirName = std::string("smoke_canInferOnUserContext") + (with_auto_batch ? "_WITH_AUTO_BATCHING": "");
            ov::test::utils::removeFilesWithExt(cacheDirName, "blob");
            ov::test::utils::removeFilesWithExt(cacheDirName, "cl_cache");
            ov::test::utils::removeDir(cacheDirName);
            ie.set_property(ov::cache_dir(cacheDirName));
        }

        using namespace ov::preprocess;
        auto p = PrePostProcessor(fn_ptr);
        p.input().tensor().set_element_type(ov::element::i8);
        p.input().preprocess().convert_element_type(ov::element::f32);
        auto function = p.build();

        auto exec_net_regular = ie.compile_model(function, deviceName);
        auto input = function->get_parameters().at(0);
        auto output = function->get_results().at(0);

        // regular inference
        auto inf_req_regular = exec_net_regular.create_infer_request();
        auto fakeImageData = ov::test::utils::create_and_fill_tensor(input->get_element_type(), input->get_shape());
        inf_req_regular.set_tensor(input, fakeImageData);

        inf_req_regular.infer();
        auto output_tensor_regular = inf_req_regular.get_tensor(exec_net_regular.output());

        // inference using remote tensor
        auto ocl_instance = std::make_shared<OpenCL>();

        auto remote_context = ov::intel_gpu::ocl::ClContext(ie, ocl_instance->_context.get());
        auto exec_net_shared = ie.compile_model(function, remote_context, config);
        auto inf_req_shared = exec_net_shared.create_infer_request();
        inf_req_shared.set_tensor(input, fakeImageData);

        inf_req_shared.infer();
        auto output_tensor_shared = inf_req_shared.get_tensor(output);

        // compare results
        {
            ASSERT_EQ(output->get_element_type(), ov::element::f32);
            ASSERT_EQ(output_tensor_regular.get_size(), output_tensor_shared.get_size());
            OV_ASSERT_NO_THROW(output_tensor_regular.data());
            OV_ASSERT_NO_THROW(output_tensor_shared.data());
            ov::test::utils::compare(output_tensor_regular, output_tensor_shared);
        }

        if (is_caching_test) {
            ov::test::utils::removeFilesWithExt(cacheDirName, "blob");
            ov::test::utils::removeFilesWithExt(cacheDirName, "cl_cache");
            ov::test::utils::removeDir(cacheDirName);
        }
    }

    void run_smoke_canInferOnUserContextWithMultipleDevices(bool is_caching_test) {
        auto ie = ov::Core();

        std::string cacheDirName;
        if (is_caching_test) {
            auto with_auto_batch = this->GetParam();
            cacheDirName = std::string("smoke_canInferOnUserContextWithMultipleDevices") + (with_auto_batch ? "_WITH_AUTO_BATCHING": "");
            ov::test::utils::removeFilesWithExt(cacheDirName, "blob");
            ov::test::utils::removeFilesWithExt(cacheDirName, "cl_cache");
            ov::test::utils::removeDir(cacheDirName);
            ie.set_property(ov::cache_dir(cacheDirName));
        }

        using namespace ov::preprocess;
        auto p = PrePostProcessor(fn_ptr);
        p.input().tensor().set_element_type(ov::element::i8);
        p.input().preprocess().convert_element_type(ov::element::f32);
        auto function = p.build();

        auto exec_net_regular = ie.compile_model(function, deviceName);
        auto input = function->get_parameters().at(0);
        auto output = function->get_results().at(0);

        // regular inference
        auto inf_req_regular = exec_net_regular.create_infer_request();
        auto fakeImageData = ov::test::utils::create_and_fill_tensor(input->get_element_type(), input->get_shape());
        inf_req_regular.set_tensor(input, fakeImageData);

        inf_req_regular.infer();
        auto output_tensor_regular = inf_req_regular.get_tensor(exec_net_regular.output());

        // inference using remote tensor

        auto ocl_instance_tmp = std::make_shared<OpenCL>();
        cl::Context multi_device_ctx({ocl_instance_tmp->_device, ocl_instance_tmp->_device});
        auto ocl_instance = std::make_shared<OpenCL>(multi_device_ctx.get());

        auto remote_context = ov::intel_gpu::ocl::ClContext(ie, ocl_instance->_context.get(), 1);

        ASSERT_EQ(remote_context.get_device_name(), "GPU.0");
        auto exec_net_shared = ie.compile_model(function, remote_context, config);
        auto inf_req_shared = exec_net_shared.create_infer_request();
        inf_req_shared.set_tensor(input, fakeImageData);

        inf_req_shared.infer();
        auto output_tensor_shared = inf_req_shared.get_tensor(output);

        // compare results
        {
            ASSERT_EQ(output->get_element_type(), ov::element::f32);
            ASSERT_EQ(output_tensor_regular.get_size(), output_tensor_shared.get_size());
            OV_ASSERT_NO_THROW(output_tensor_regular.data());
            OV_ASSERT_NO_THROW(output_tensor_shared.data());
            ov::test::utils::compare(output_tensor_regular, output_tensor_shared);
        }

        if (is_caching_test) {
            ov::test::utils::removeFilesWithExt(cacheDirName, "blob");
            ov::test::utils::removeFilesWithExt(cacheDirName, "cl_cache");
            ov::test::utils::removeDir(cacheDirName);
        }
    }

    void run_smoke_canInferOnUserQueue_out_of_order(bool is_caching_test) {
        auto ie = ov::Core();

        std::string cacheDirName;
        if (is_caching_test) {
            auto with_auto_batch = this->GetParam();
            cacheDirName = std::string("smoke_canInferOnUserQueue_out_of_order") + (with_auto_batch ? "_WITH_AUTO_BATCHING": "");
            ov::test::utils::removeFilesWithExt(cacheDirName, "blob");
            ov::test::utils::removeFilesWithExt(cacheDirName, "cl_cache");
            ov::test::utils::removeDir(cacheDirName);
            ie.set_property(ov::cache_dir(cacheDirName));
        }

        using namespace ov::preprocess;
        auto p = PrePostProcessor(fn_ptr);
        p.input().tensor().set_element_type(ov::element::i8);
        p.input().preprocess().convert_element_type(ov::element::f32);
        auto function = p.build();

        auto exec_net_regular = ie.compile_model(function, deviceName);
        auto input = function->get_parameters().at(0);
        auto output = function->get_results().at(0);

        // regular inference
        auto inf_req_regular = exec_net_regular.create_infer_request();
        auto fakeImageData = ov::test::utils::create_and_fill_tensor(input->get_element_type(), input->get_shape());
        inf_req_regular.set_tensor(input, fakeImageData);

        inf_req_regular.infer();
        auto output_tensor_regular = inf_req_regular.get_tensor(exec_net_regular.output());

        auto in_size = ov::shape_size(input->get_output_shape(0)) * input->get_output_element_type(0).size();
        auto out_size = ov::shape_size(output->get_output_shape(0)) * output->get_output_element_type(0).size();

        // inference using remote tensor
        auto ocl_instance = std::make_shared<OpenCL>();
        cl_int err;

        // Allocate shared buffers for input and output data which will be set to infer request
        cl::Buffer shared_input_buffer(ocl_instance->_context, CL_MEM_READ_WRITE, in_size, NULL, &err);
        cl::Buffer shared_output_buffer(ocl_instance->_context, CL_MEM_READ_WRITE, out_size, NULL, &err);

        auto remote_context = ov::intel_gpu::ocl::ClContext(ie, ocl_instance->_queue.get());
        auto exec_net_shared = ie.compile_model(function, remote_context); // no auto-batching support, so no config is passed
        auto gpu_context = exec_net_shared.get_context().as<ov::intel_gpu::ocl::ClContext>();

        auto gpu_in_tensor = gpu_context.create_tensor(input->get_output_element_type(0), input->get_output_shape(0), shared_input_buffer);
        auto gpu_out_tensor = gpu_context.create_tensor(output->get_output_element_type(0), output->get_output_shape(0), shared_output_buffer);
        auto out_tensor = ov::test::utils::create_and_fill_tensor(output->get_output_element_type(0), output->get_output_shape(0));

        auto inf_req_shared = exec_net_shared.create_infer_request();
        inf_req_shared.set_tensor(input, gpu_in_tensor);
        inf_req_shared.set_tensor(output, gpu_out_tensor);

        // 1. Pre-processing. Enqueue non-blocking copy from host ptr to shared device input buffer and barrier to ensure that copy is finished before
        // inference primitives starts execution
        {
            void* buffer = fakeImageData.data();
            ocl_instance->_queue.enqueueWriteBuffer(shared_input_buffer, false, 0, in_size, buffer);
            ocl_instance->_queue.enqueueBarrierWithWaitList(nullptr, nullptr);
        }

        // 2. Enqueue inference primitives. With shared queue this call ensures that all kernels are scheduled to the corresponding queue
        // before giving the control back
        inf_req_shared.start_async();

        // 3. Post-processing. Enqueue copy from shared blob with inference result to another output blob
        // Enqueue barrier with empty wait list is needed to ensure that previous kernels are finished before copying the data. It's needed here since we
        // create OOO queue.
        // Note: inf_req_shared.wait() can be dropped in some cases, but if plugin-side post-processing is required,
        // then the result may be incorrect without Wait().
        {
            ocl_instance->_queue.enqueueBarrierWithWaitList(nullptr, nullptr);
            ocl_instance->_queue.enqueueReadBuffer(shared_output_buffer, false, 0, out_size, out_tensor.data(), nullptr, nullptr);
        }

        // 4. Wait for infer request and post-processing completion
        ocl_instance->_queue.finish();

        // compare results
        {
            ASSERT_EQ(output->get_element_type(), ov::element::f32);
            ASSERT_EQ(output_tensor_regular.get_size(), out_tensor.get_size());
            OV_ASSERT_NO_THROW(output_tensor_regular.data());
            ov::test::utils::compare(output_tensor_regular, out_tensor);
        }

        if (is_caching_test) {
            ov::test::utils::removeFilesWithExt(cacheDirName, "blob");
            ov::test::utils::removeFilesWithExt(cacheDirName, "cl_cache");
            ov::test::utils::removeDir(cacheDirName);
        }
    }

    void run_smoke_canInferOnUserQueue_in_order(bool is_caching_test) {
        auto ie = ov::Core();

        std::string cacheDirName;
        if (is_caching_test) {
            auto with_auto_batch = this->GetParam();
            cacheDirName = std::string("smoke_canInferOnUserQueue_in_order") + (with_auto_batch ? "_WITH_AUTO_BATCHING": "");
            ov::test::utils::removeFilesWithExt(cacheDirName, "blob");
            ov::test::utils::removeFilesWithExt(cacheDirName, "cl_cache");
            ov::test::utils::removeDir(cacheDirName);
            ie.set_property(ov::cache_dir(cacheDirName));
        }

        using namespace ov::preprocess;
        auto p = PrePostProcessor(fn_ptr);
        p.input().tensor().set_element_type(ov::element::i8);
        p.input().preprocess().convert_element_type(ov::element::f32);
        auto function = p.build();

        auto exec_net_regular = ie.compile_model(function, deviceName);
        auto input = function->get_parameters().at(0);
        auto output = function->get_results().at(0);

        // regular inference
        auto inf_req_regular = exec_net_regular.create_infer_request();
        auto fakeImageData = ov::test::utils::create_and_fill_tensor(input->get_element_type(), input->get_shape());
        inf_req_regular.set_tensor(input, fakeImageData);

        inf_req_regular.infer();
        auto output_tensor_regular = inf_req_regular.get_tensor(exec_net_regular.output());

        auto in_size = ov::shape_size(input->get_output_shape(0)) * input->get_output_element_type(0).size();
        auto out_size = ov::shape_size(output->get_output_shape(0)) * output->get_output_element_type(0).size();

        // inference using remote tensor
        auto ocl_instance = std::make_shared<OpenCL>();
        ocl_instance->_queue = cl::CommandQueue(ocl_instance->_context, ocl_instance->_device);
        cl_int err;

        // Allocate shared buffers for input and output data which will be set to infer request
        cl::Buffer shared_input_buffer(ocl_instance->_context, CL_MEM_READ_WRITE, in_size, NULL, &err);
        cl::Buffer shared_output_buffer(ocl_instance->_context, CL_MEM_READ_WRITE, out_size, NULL, &err);

        auto remote_context = ov::intel_gpu::ocl::ClContext(ie, ocl_instance->_queue.get());
        auto exec_net_shared = ie.compile_model(function, remote_context); // no auto-batching support, so no config is passed
        auto gpu_context = exec_net_shared.get_context().as<ov::intel_gpu::ocl::ClContext>();

        auto gpu_in_tensor = gpu_context.create_tensor(input->get_output_element_type(0), input->get_output_shape(0), shared_input_buffer);
        auto gpu_out_tensor = gpu_context.create_tensor(output->get_output_element_type(0), output->get_output_shape(0), shared_output_buffer);
        auto out_tensor = ov::test::utils::create_and_fill_tensor(output->get_output_element_type(0), output->get_output_shape(0));

        auto inf_req_shared = exec_net_shared.create_infer_request();
        inf_req_shared.set_tensor(input, gpu_in_tensor);
        inf_req_shared.set_tensor(output, gpu_out_tensor);

        // 1. Pre-processing. Enqueue non-blocking copy from host ptr to shared device input buffer
        {
            void* buffer = fakeImageData.data();
            ocl_instance->_queue.enqueueWriteBuffer(shared_input_buffer, false, 0, in_size, buffer);
        }

        // 2. Enqueue inference primitives. With shared queue this call ensures that all kernels are scheduled to the corresponding queue
        // before giving the control back
        inf_req_shared.start_async();

        // 3. Post-processing. Enqueue copy from shared blob with inference result to another output blob
        // Note: inf_req_shared.Wait() can be dropped in some cases, but if plugin-side post-processing is required,
        // then the result may be incorrect without Wait().
        {
            ocl_instance->_queue.enqueueReadBuffer(shared_output_buffer, false, 0, out_size, out_tensor.data(), nullptr, nullptr);
        }

        // 4. Wait for infer request and post-processing completion
        ocl_instance->_queue.finish();

        // compare results
        {
            ASSERT_EQ(output->get_element_type(), ov::element::f32);
            ASSERT_EQ(output_tensor_regular.get_size(), out_tensor.get_size());
            OV_ASSERT_NO_THROW(output_tensor_regular.data());
            ov::test::utils::compare(output_tensor_regular, out_tensor);
        }

        if (is_caching_test) {
            ov::test::utils::removeFilesWithExt(cacheDirName, "blob");
            ov::test::utils::removeFilesWithExt(cacheDirName, "cl_cache");
            ov::test::utils::removeDir(cacheDirName);
        }
    }

    void run_smoke_canInferOnUserQueue_infer_call_many_times(bool is_caching_test) {
        auto ie = ov::Core();

        std::string cacheDirName;
        if (is_caching_test) {
            auto with_auto_batch = this->GetParam();
            cacheDirName = std::string("smoke_canInferOnUserQueue_infer_call_many_times") + (with_auto_batch ? "_WITH_AUTO_BATCHING": "");
            ov::test::utils::removeFilesWithExt(cacheDirName, "blob");
            ov::test::utils::removeFilesWithExt(cacheDirName, "cl_cache");
            ov::test::utils::removeDir(cacheDirName);
            ie.set_property(ov::cache_dir(cacheDirName));
        }

        using namespace ov::preprocess;
        auto p = PrePostProcessor(fn_ptr);
        p.input().tensor().set_element_type(ov::element::i8);
        p.input().preprocess().convert_element_type(ov::element::f32);
        auto function = p.build();

        auto exec_net_regular = ie.compile_model(function, deviceName);
        auto input = function->get_parameters().at(0);
        auto output = function->get_results().at(0);

        // regular inference
        auto inf_req_regular = exec_net_regular.create_infer_request();
        auto fakeImageData = ov::test::utils::create_and_fill_tensor(input->get_element_type(), input->get_shape());
        inf_req_regular.set_tensor(input, fakeImageData);

        inf_req_regular.infer();
        auto output_tensor_regular = inf_req_regular.get_tensor(exec_net_regular.output());

        auto in_size = ov::shape_size(input->get_output_shape(0)) * input->get_output_element_type(0).size();
        auto out_size = ov::shape_size(output->get_output_shape(0)) * output->get_output_element_type(0).size();

        // inference using remote tensor
        auto ocl_instance = std::make_shared<OpenCL>();
        ocl_instance->_queue = cl::CommandQueue(ocl_instance->_context, ocl_instance->_device);
        cl_int err;

        // Allocate shared buffers for input and output data which will be set to infer request
        cl::Buffer shared_input_buffer(ocl_instance->_context, CL_MEM_READ_WRITE, in_size, NULL, &err);
        cl::Buffer shared_output_buffer(ocl_instance->_context, CL_MEM_READ_WRITE, out_size, NULL, &err);

        auto remote_context = ov::intel_gpu::ocl::ClContext(ie, ocl_instance->_queue.get());
        auto exec_net_shared = ie.compile_model(function, remote_context); // no auto-batching support, so no config is passed
        auto gpu_context = exec_net_shared.get_context().as<ov::intel_gpu::ocl::ClContext>();

        auto gpu_in_tensor = gpu_context.create_tensor(input->get_output_element_type(0), input->get_output_shape(0), shared_input_buffer);
        auto gpu_out_tensor = gpu_context.create_tensor(output->get_output_element_type(0), output->get_output_shape(0), shared_output_buffer);
        auto out_tensor = ov::test::utils::create_and_fill_tensor(output->get_output_element_type(0), output->get_output_shape(0));

        auto inf_req_shared = exec_net_shared.create_infer_request();
        inf_req_shared.set_tensor(input, gpu_in_tensor);
        inf_req_shared.set_tensor(output, gpu_out_tensor);

        // 1. Pre-processing. Enqueue non-blocking copy from host ptr to shared device input buffer
        {
            void* buffer = fakeImageData.data();
            ocl_instance->_queue.enqueueWriteBuffer(shared_input_buffer, false, 0, in_size, buffer);
        }

        // 2. Enqueue inference primitives. Synchronous infer() call waits for completion of the result, thus results of the first iterations are discarded
        for (size_t i = 0; i < 10; i++) {
            inf_req_shared.infer();
        }

        // 3. Post-processing. Enqueue copy from shared blob with inference result to another output blob
        // Note: inf_req_shared.Wait() can be dropped in some cases, but if plugin-side post-processing is required,
        // then the result may be incorrect without Wait().
        {
            ocl_instance->_queue.enqueueReadBuffer(shared_output_buffer, false, 0, out_size, out_tensor.data(), nullptr, nullptr);
        }

        // 4. Wait for infer request and post-processing completion
        ocl_instance->_queue.finish();

        // compare results
        {
            ASSERT_EQ(output->get_element_type(), ov::element::f32);
            ASSERT_EQ(output_tensor_regular.get_size(), out_tensor.get_size());
            OV_ASSERT_NO_THROW(output_tensor_regular.data());
            ov::test::utils::compare(output_tensor_regular, out_tensor);
        }

        if (is_caching_test) {
            ov::test::utils::removeFilesWithExt(cacheDirName, "blob");
            ov::test::utils::removeFilesWithExt(cacheDirName, "cl_cache");
            ov::test::utils::removeDir(cacheDirName);
        }
    }

    void run_smoke_canCreateManyTensorsOnSameMem(bool is_caching_test) {
        bool with_auto_batching = GetParam();
        if (with_auto_batching)
            GTEST_SKIP();

        auto ocl_instance = std::make_shared<OpenCL>();
        if (!ocl_instance->supports_usm())
            GTEST_SKIP();

        auto input = fn_ptr->get_parameters().at(0);
        ov::Shape input_shape = input->get_shape();
        auto imSize = ov::shape_size(input_shape);
        void* usm_ptr = ocl_instance->allocate_usm_host_buffer(imSize*sizeof(float));

        auto ie = ov::Core();
        auto remote_context = ov::intel_gpu::ocl::ClContext(ie, ocl_instance->_context.get());

        std::string cacheDirName;
        if (is_caching_test) {
            auto with_auto_batch = this->GetParam();
            cacheDirName = std::string("smoke_canCreateManyTensorsOnSameMem") + (with_auto_batch ? "_WITH_AUTO_BATCHING": "");
            ov::test::utils::removeFilesWithExt(cacheDirName, "blob");
            ov::test::utils::removeFilesWithExt(cacheDirName, "cl_cache");
            ov::test::utils::removeDir(cacheDirName);
            ie.set_property(ov::cache_dir(cacheDirName));

            auto tmp_model = ie.compile_model(fn_ptr, remote_context, config);
        }

        auto model = ie.compile_model(fn_ptr, remote_context, config);
        auto infer_request = model.create_infer_request();
        for (int i = 0; i < 10; ++i) {
            auto input = model.input();
            auto cl_context = model.get_context().as<ov::intel_gpu::ocl::ClContext>();
            ov::RemoteTensor input_tensor = cl_context.create_tensor(
                input.get_element_type(), input.get_shape(), usm_ptr);
            infer_request.set_tensor(input.get_any_name(), input_tensor);
            infer_request.start_async();
            infer_request.wait();
        }

        if (is_caching_test) {
            ov::test::utils::removeFilesWithExt(cacheDirName, "blob");
            ov::test::utils::removeFilesWithExt(cacheDirName, "cl_cache");
            ov::test::utils::removeDir(cacheDirName);
        }
    }
};

TEST_P(OVRemoteTensor_TestsWithContext, smoke_canInferOnUserContext) {
    this->run_smoke_canInferOnUserContext(false);
}

TEST_P(OVRemoteTensor_TestsWithContext, smoke_canInferOnUserContext_cached) {
    this->run_smoke_canInferOnUserContext(true);
}

TEST_P(OVRemoteTensor_TestsWithContext, smoke_canInferOnUserContextWithMultipleDevices) {
    this->run_smoke_canInferOnUserContextWithMultipleDevices(false);
}

TEST_P(OVRemoteTensor_TestsWithContext, smoke_canInferOnUserQueue_out_of_order) {
    this->run_smoke_canInferOnUserQueue_out_of_order(false);
}

TEST_P(OVRemoteTensor_TestsWithContext, smoke_canInferOnUserQueue_out_of_order_cached) {
    this->run_smoke_canInferOnUserQueue_out_of_order(true);
}

TEST_P(OVRemoteTensor_TestsWithContext, smoke_canInferOnUserQueue_in_order) {
    this->run_smoke_canInferOnUserQueue_in_order(false);
}

TEST_P(OVRemoteTensor_TestsWithContext, smoke_canInferOnUserQueue_in_order_cached) {
    this->run_smoke_canInferOnUserQueue_in_order(true);
}

TEST_P(OVRemoteTensor_TestsWithContext, smoke_canInferOnUserQueue_infer_call_many_times) {
    this->run_smoke_canInferOnUserQueue_infer_call_many_times(false);
}

TEST_P(OVRemoteTensor_TestsWithContext, smoke_canInferOnUserQueue_infer_call_many_times_cached) {
    this->run_smoke_canInferOnUserQueue_infer_call_many_times(true);
}

TEST_P(OVRemoteTensor_TestsWithContext, smoke_canCreateManyTensorsOnSameMem) {
    this->run_smoke_canCreateManyTensorsOnSameMem(false);
}

TEST_P(OVRemoteTensor_TestsWithContext, smoke_canCreateManyTensorsOnSameMem_cached) {
    this->run_smoke_canCreateManyTensorsOnSameMem(true);
}

INSTANTIATE_TEST_SUITE_P(smoke_RemoteTensor, OVRemoteTensor_TestsWithContext, ::testing::ValuesIn(ov_with_auto_batching),
                         OVRemoteTensor_TestsWithContext::getTestCaseName);


TEST_F(OVRemoteTensor_Test, NV12toGray) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    const int height = 8;
    const int width = 8;
    const int feature = 1;

    // ------------------------------------------------------
    // Prepare input data
    ov::test::utils::InputGenerateData in_data;
    in_data.start_from = 0;
    in_data.range = 50;
    ov::Tensor fake_image = ov::test::utils::create_and_fill_tensor(ov::element::i8, {1, height, width, feature}, in_data);
    ov::Tensor fake_image_regular = ov::test::utils::create_and_fill_tensor(ov::element::f32, {1, height, width, feature });

    auto image_ptr = static_cast<uint8_t*>(fake_image.data());
    auto image_ptr_regular = static_cast<float*>(fake_image_regular.data());
    // Apply NV12 (Surface) -> Gray conversion for regular blob
    for (size_t i = 0; i < fake_image.get_size(); i++) {
        auto val = static_cast<float>(image_ptr[i]) / 255;
        val *= 296.82f;
        val += -18.624f;
        val = val < 0 ? 0 : val > 255 ? 255 : val;
        image_ptr_regular[i] = val;
    }

    auto core = ov::Core();

    // ------------------------------------------------------
    // inference using remote tensor
    auto fn_ptr_remote = ov::test::utils::make_conv_pool_relu({1, feature, height, width});

    using namespace ov::preprocess;

    auto p = PrePostProcessor(fn_ptr_remote);
    p.input().tensor().set_element_type(ov::element::u8)
                      .set_layout("NHWC")
                      .set_memory_type(ov::intel_gpu::memory_type::surface);
    p.input().model().set_layout("NCHW");
    auto function = p.build();

    auto param_input_y = fn_ptr_remote->get_parameters().at(0);

    auto exec_net = core.compile_model(function, ov::test::utils::DEVICE_GPU);
    auto inf_req_remote = exec_net.create_infer_request();

    auto cldnn_context = exec_net.get_context().as<ov::intel_gpu::ocl::ClContext>();
    cl_context ctx = cldnn_context.get();
    auto ocl_instance = std::make_shared<OpenCL>(ctx);
    cl_int err;

    cl_image_format image_format;
    cl_image_desc image_desc = { 0 };
    image_format.image_channel_order = CL_R;
    image_format.image_channel_data_type = CL_UNORM_INT8;
    image_desc.image_type = CL_MEM_OBJECT_IMAGE2D;
    image_desc.image_width = width;
    image_desc.image_height = height;
    cl_mem nv12_image_plane_y = clCreateImage(ocl_instance->_context.get(), CL_MEM_READ_WRITE, &image_format, &image_desc, NULL, &err);
    ASSERT_EQ(err, 0);

    size_t origin[3] = { 0, 0, 0 };
    size_t y_region[3] = { (size_t)width, (size_t)height, 1 };

    err = clEnqueueWriteImage(ocl_instance->_queue.get(), nv12_image_plane_y,
        true, origin, y_region, 0, 0, fake_image.data(), 0, NULL, NULL);
    ASSERT_EQ(err, 0);

    cl::Image2D img_y = cl::Image2D(nv12_image_plane_y);

    auto tensor_remote_y = cldnn_context.create_tensor(param_input_y->get_element_type(), fake_image.get_shape(), img_y);
    inf_req_remote.set_tensor(*param_input_y->output(0).get_tensor().get_names().begin(), tensor_remote_y);

    inf_req_remote.infer();
    auto output_tensor_shared = inf_req_remote.get_tensor(function->get_results().at(0));

    // ------------------------------------------------------
    // regular inference
    auto fn_ptr_regular = ov::test::utils::make_conv_pool_relu({1, feature, height, width});

    auto p_reg = PrePostProcessor(fn_ptr_regular);
    p_reg.input().tensor().set_element_type(ov::element::f32)
                          .set_layout("NHWC")
                          .set_memory_type(ov::intel_gpu::memory_type::buffer);
    p_reg.input().model().set_layout("NCHW");
    auto function_regular = p_reg.build();

    auto param_input_y_regular = function_regular->get_parameters().at(0);

    auto exec_net_regular = core.compile_model(function_regular, ov::test::utils::DEVICE_GPU);
    auto inf_req_regular = exec_net_regular.create_infer_request();
    inf_req_regular.set_tensor(param_input_y_regular, fake_image_regular);

    inf_req_regular.infer();
    auto output_tensor_regular = inf_req_regular.get_tensor(exec_net_regular.output());

    // ------------------------------------------------------
    // compare results
    ASSERT_EQ(output_tensor_regular.get_size(), output_tensor_shared.get_size());
    OV_ASSERT_NO_THROW(output_tensor_regular.data());
    OV_ASSERT_NO_THROW(output_tensor_shared.data());
    float thr = 0.1f;
    ov::test::utils::compare(output_tensor_shared, output_tensor_regular, thr);
}

TEST_F(OVRemoteTensor_Test, NV12toBGR_image_ConvertTranspose) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    const int height = 8;
    const int width = 8;

    // ------------------------------------------------------
    // Prepare input data
    ov::test::utils::InputGenerateData in_data;
    in_data.start_from = 0;
    in_data.range = 50;
    ov::Tensor fake_image_data_y = ov::test::utils::create_and_fill_tensor(ov::element::u8, {1, height, width, 1}, in_data);
    in_data.range = 256;
    ov::Tensor fake_image_data_uv = ov::test::utils::create_and_fill_tensor(ov::element::u8, {1, height / 2, width / 2, 2}, in_data);

    auto ie = ov::Core();

    // ------------------------------------------------------
    // inference using remote tensor
    auto fn_ptr_remote = ov::test::utils::make_convert_transpose({1, 3, height, width});

    using namespace ov::preprocess;
    auto p = PrePostProcessor(fn_ptr_remote);
    p.input().tensor().set_element_type(ov::element::u8)
                      .set_color_format(ColorFormat::NV12_TWO_PLANES, {"y", "uv"})
                      .set_memory_type(ov::intel_gpu::memory_type::surface);
    p.input().preprocess().convert_color(ColorFormat::BGR);
    p.input().model().set_layout("NCHW");
    auto function = p.build();

    auto param_input_y = fn_ptr_remote->get_parameters().at(0);
    auto param_input_uv = fn_ptr_remote->get_parameters().at(1);

    auto exec_net_b = ie.compile_model(function, ov::test::utils::DEVICE_GPU);
    auto inf_req_remote = exec_net_b.create_infer_request();

    auto cldnn_context = exec_net_b.get_context().as<ov::intel_gpu::ocl::ClContext>();
    cl_context ctx = cldnn_context.get();
    auto ocl_instance = std::make_shared<OpenCL>(ctx);
    cl_int err;

    cl_image_format image_format;
    cl_image_desc image_desc = { 0 };
    image_format.image_channel_order = CL_R;
    image_format.image_channel_data_type = CL_UNORM_INT8;
    image_desc.image_type = CL_MEM_OBJECT_IMAGE2D;
    image_desc.image_width = width;
    image_desc.image_height = height;
    cl_mem nv12_image_plane_y = clCreateImage(ocl_instance->_context.get(), CL_MEM_READ_WRITE, &image_format, &image_desc, NULL, &err);
    ASSERT_EQ(err, 0);

    image_format.image_channel_order = CL_RG;
    image_desc.image_width = width / 2;
    image_desc.image_height = height / 2;
    cl_mem nv12_image_plane_uv = clCreateImage(ocl_instance->_context.get(), CL_MEM_READ_WRITE, &image_format, &image_desc, NULL, &err);
    ASSERT_EQ(err, 0);

    size_t origin[3] = { 0, 0, 0 };
    size_t y_region[3] = { (size_t)width, (size_t)height, 1 };
    size_t uv_region[3] = { (size_t)width / 2, (size_t)height / 2, 1 };

    err = clEnqueueWriteImage(ocl_instance->_queue.get(), nv12_image_plane_y,
        true, origin, y_region, 0, 0, fake_image_data_y.data(), 0, NULL, NULL);
    ASSERT_EQ(err, 0);

    err = clEnqueueWriteImage(ocl_instance->_queue.get(), nv12_image_plane_uv,
        true, origin, uv_region, 0, 0, fake_image_data_uv.data(), 0, NULL, NULL);
    ASSERT_EQ(err, 0);

    cl::Image2D img_y = cl::Image2D(nv12_image_plane_y);
    cl::Image2D img_uv = cl::Image2D(nv12_image_plane_uv);

    auto nv12 = cldnn_context.create_tensor_nv12(img_y, img_uv);

    auto tensor_remote_y = nv12.first;
    auto tensor_remote_uv = nv12.second;

    inf_req_remote.set_tensor(*param_input_y->output(0).get_tensor().get_names().begin(), tensor_remote_y);
    inf_req_remote.set_tensor(*param_input_uv->output(0).get_tensor().get_names().begin(), tensor_remote_uv);

    inf_req_remote.infer();

    auto output_tensor_shared = inf_req_remote.get_tensor(function->get_results().at(0));

    // ------------------------------------------------------
    // regular inference
    auto fn_ptr_regular = ov::test::utils::make_convert_transpose({1, 3, height, width});

    using namespace ov::preprocess;
    auto p_reg = PrePostProcessor(fn_ptr_regular);
    p_reg.input().tensor().set_element_type(ov::element::u8)
                          .set_color_format(ColorFormat::NV12_TWO_PLANES, {"y", "uv"})
                          .set_memory_type(ov::intel_gpu::memory_type::buffer);
    p_reg.input().preprocess().convert_color(ColorFormat::BGR);
    p_reg.input().model().set_layout("NCHW");
    auto function_regular = p_reg.build();

    auto exec_net_regular = ie.compile_model(function_regular, ov::test::utils::DEVICE_GPU);
    auto inf_req_regular = exec_net_regular.create_infer_request();
    inf_req_regular.set_tensor(param_input_y, fake_image_data_y);
    inf_req_regular.set_tensor(param_input_uv, fake_image_data_uv);

    inf_req_regular.infer();
    auto output_tensor_regular = inf_req_regular.get_tensor(exec_net_regular.output());

    // ------------------------------------------------------
    // compare results
    ASSERT_EQ(output_tensor_regular.get_size(), output_tensor_shared.get_size());
    OV_ASSERT_NO_THROW(output_tensor_regular.data());
    OV_ASSERT_NO_THROW(output_tensor_shared.data());
    float thr = 0.1f;
    ov::test::utils::compare(output_tensor_shared, output_tensor_regular, thr);
}

TEST_F(OVRemoteTensor_Test, NV12toBGR_image_single_plane) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    const int height = 16;
    const int width = 16;

    // ------------------------------------------------------
    // Prepare input data
    ov::test::utils::InputGenerateData in_data;
    in_data.start_from = 0;
    in_data.range = 50;
    ov::Tensor fake_image_data_yuv = ov::test::utils::create_and_fill_tensor(ov::element::u8, {1, height * 3 / 2, width, 1}, in_data);

    auto ie = ov::Core();

    // ------------------------------------------------------
    // inference using remote tensor
    auto fn_ptr_remote = ov::test::utils::make_conv_pool_relu({1, 3, height, width});

    using namespace ov::preprocess;
    auto p = PrePostProcessor(fn_ptr_remote);
    p.input().tensor().set_element_type(ov::element::u8)
                      .set_color_format(ColorFormat::NV12_SINGLE_PLANE)
                      .set_memory_type(ov::intel_gpu::memory_type::surface);
    p.input().preprocess().convert_color(ColorFormat::BGR);
    p.input().model().set_layout("NCHW");
    auto function = p.build();

    auto param_input_yuv = fn_ptr_remote->get_parameters().at(0);

    auto exec_net_b = ie.compile_model(function, ov::test::utils::DEVICE_GPU);
    auto inf_req_remote = exec_net_b.create_infer_request();

    auto cldnn_context = exec_net_b.get_context().as<ov::intel_gpu::ocl::ClContext>();
    cl_context ctx = cldnn_context.get();
    auto ocl_instance = std::make_shared<OpenCL>(ctx);
    cl_int err;

    cl_image_format image_format;
    cl_image_desc image_desc = { 0 };
    image_format.image_channel_order = CL_R;
    image_format.image_channel_data_type = CL_UNORM_INT8;
    image_desc.image_type = CL_MEM_OBJECT_IMAGE2D;
    image_desc.image_width = width;
    image_desc.image_height = height * 3 / 2;
    cl_mem nv12_image_plane_yuv = clCreateImage(ocl_instance->_context.get(), CL_MEM_READ_WRITE, &image_format, &image_desc, NULL, &err);
    ASSERT_EQ(err, 0);

    size_t origin[3] = { 0, 0, 0 };
    size_t yuv_region[3] = { (size_t)width, (size_t)height * 3 / 2, 1 };

    err = clEnqueueWriteImage(ocl_instance->_queue.get(), nv12_image_plane_yuv,
        true, origin, yuv_region, 0, 0, fake_image_data_yuv.data(), 0, NULL, NULL);
    ASSERT_EQ(err, 0);

    cl::Image2D img_yuv = cl::Image2D(nv12_image_plane_yuv);
    auto tensor_remote_yuv = cldnn_context.create_tensor(param_input_yuv->get_element_type(), fake_image_data_yuv.get_shape(), img_yuv);

    inf_req_remote.set_tensor(*param_input_yuv->output(0).get_tensor().get_names().begin(), tensor_remote_yuv);
    inf_req_remote.infer();

    auto output_tensor_shared = inf_req_remote.get_tensor(function->get_results().at(0));

    // ------------------------------------------------------
    // regular inference
    auto fn_ptr_regular = ov::test::utils::make_conv_pool_relu({1, 3, height, width});

    using namespace ov::preprocess;
    auto p_reg = PrePostProcessor(fn_ptr_regular);
    p_reg.input().tensor().set_element_type(ov::element::u8)
                          .set_color_format(ColorFormat::NV12_SINGLE_PLANE)
                          .set_memory_type(ov::intel_gpu::memory_type::buffer);
    p_reg.input().preprocess().convert_color(ColorFormat::BGR);
    p_reg.input().model().set_layout("NCHW");
    auto function_regular = p_reg.build();

    auto exec_net_regular = ie.compile_model(function_regular, ov::test::utils::DEVICE_GPU);
    auto inf_req_regular = exec_net_regular.create_infer_request();
    inf_req_regular.set_tensor(param_input_yuv, fake_image_data_yuv);

    inf_req_regular.infer();
    auto output_tensor_regular = inf_req_regular.get_tensor(exec_net_regular.output());

    // ------------------------------------------------------
    // compare results
    ASSERT_EQ(output_tensor_regular.get_size(), output_tensor_shared.get_size());
    OV_ASSERT_NO_THROW(output_tensor_regular.data());
    OV_ASSERT_NO_THROW(output_tensor_shared.data());
    float thr = 0.1f;
    ov::test::utils::compare(output_tensor_shared, output_tensor_regular, thr);
}

TEST_F(OVRemoteTensor_Test, NV12toBGR_image_two_planes) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    const int height = 16;
    const int width = 16;

    // ------------------------------------------------------
    // Prepare input data
    ov::test::utils::InputGenerateData in_data;
    in_data.start_from = 0;
    in_data.range = 50;
    ov::Tensor fake_image_data_y = ov::test::utils::create_and_fill_tensor(ov::element::u8, {1, height, width, 1}, in_data);
    in_data.range = 256;
    ov::Tensor fake_image_data_uv = ov::test::utils::create_and_fill_tensor(ov::element::u8, {1, height / 2, width / 2, 2}, in_data);

    auto ie = ov::Core();

    // ------------------------------------------------------
    // inference using remote tensor
    auto fn_ptr_remote = ov::test::utils::make_conv_pool_relu({1, 3, height, width});

    using namespace ov::preprocess;
    auto p = PrePostProcessor(fn_ptr_remote);
    p.input().tensor().set_element_type(ov::element::u8)
                      .set_color_format(ColorFormat::NV12_TWO_PLANES, {"y", "uv"})
                      .set_memory_type(ov::intel_gpu::memory_type::surface);
    p.input().preprocess().convert_color(ColorFormat::BGR);
    p.input().model().set_layout("NCHW");
    auto function = p.build();

    auto param_input_y = fn_ptr_remote->get_parameters().at(0);
    auto param_input_uv = fn_ptr_remote->get_parameters().at(1);

    auto exec_net_b = ie.compile_model(function, ov::test::utils::DEVICE_GPU);
    auto inf_req_remote = exec_net_b.create_infer_request();

    auto cldnn_context = exec_net_b.get_context().as<ov::intel_gpu::ocl::ClContext>();
    cl_context ctx = cldnn_context.get();
    auto ocl_instance = std::make_shared<OpenCL>(ctx);
    cl_int err;

    cl_image_format image_format;
    cl_image_desc image_desc = { 0 };
    image_format.image_channel_order = CL_R;
    image_format.image_channel_data_type = CL_UNORM_INT8;
    image_desc.image_type = CL_MEM_OBJECT_IMAGE2D;
    image_desc.image_width = width;
    image_desc.image_height = height;
    cl_mem nv12_image_plane_y = clCreateImage(ocl_instance->_context.get(), CL_MEM_READ_WRITE, &image_format, &image_desc, NULL, &err);
    ASSERT_EQ(err, 0);

    image_format.image_channel_order = CL_RG;
    image_desc.image_width = width / 2;
    image_desc.image_height = height / 2;
    cl_mem nv12_image_plane_uv = clCreateImage(ocl_instance->_context.get(), CL_MEM_READ_WRITE, &image_format, &image_desc, NULL, &err);
    ASSERT_EQ(err, 0);

    size_t origin[3] = { 0, 0, 0 };
    size_t y_region[3] = { (size_t)width, (size_t)height, 1 };
    size_t uv_region[3] = { (size_t)width / 2, (size_t)height / 2, 1 };

    err = clEnqueueWriteImage(ocl_instance->_queue.get(), nv12_image_plane_y,
        true, origin, y_region, 0, 0, fake_image_data_y.data(), 0, NULL, NULL);
    ASSERT_EQ(err, 0);

    err = clEnqueueWriteImage(ocl_instance->_queue.get(), nv12_image_plane_uv,
        true, origin, uv_region, 0, 0, fake_image_data_uv.data(), 0, NULL, NULL);
    ASSERT_EQ(err, 0);

    cl::Image2D img_y = cl::Image2D(nv12_image_plane_y);
    cl::Image2D img_uv = cl::Image2D(nv12_image_plane_uv);

    auto tensor_remote_y = cldnn_context.create_tensor(param_input_y->get_element_type(), fake_image_data_y.get_shape(), img_y);
    auto tensor_remote_uv = cldnn_context.create_tensor(param_input_uv->get_element_type(), fake_image_data_uv.get_shape(), img_uv);

    inf_req_remote.set_tensor(*param_input_y->output(0).get_tensor().get_names().begin(), tensor_remote_y);
    inf_req_remote.set_tensor(*param_input_uv->output(0).get_tensor().get_names().begin(), tensor_remote_uv);

    inf_req_remote.infer();

    auto output_tensor_shared = inf_req_remote.get_tensor(function->get_results().at(0));

    // ------------------------------------------------------
    // regular inference
    auto fn_ptr_regular = ov::test::utils::make_conv_pool_relu({1, 3, height, width});

    using namespace ov::preprocess;
    auto p_reg = PrePostProcessor(fn_ptr_regular);
    p_reg.input().tensor().set_element_type(ov::element::u8)
                          .set_color_format(ColorFormat::NV12_TWO_PLANES, {"y", "uv"})
                          .set_memory_type(ov::intel_gpu::memory_type::buffer);
    p_reg.input().preprocess().convert_color(ColorFormat::BGR);
    p_reg.input().model().set_layout("NCHW");
    auto function_regular = p_reg.build();

    auto exec_net_regular = ie.compile_model(function_regular, ov::test::utils::DEVICE_GPU);
    auto inf_req_regular = exec_net_regular.create_infer_request();
    inf_req_regular.set_tensor(param_input_y, fake_image_data_y);
    inf_req_regular.set_tensor(param_input_uv, fake_image_data_uv);

    inf_req_regular.infer();
    auto output_tensor_regular = inf_req_regular.get_tensor(exec_net_regular.output());

    // ------------------------------------------------------
    // compare results
    ASSERT_EQ(output_tensor_regular.get_size(), output_tensor_shared.get_size());
    OV_ASSERT_NO_THROW(output_tensor_regular.data());
    OV_ASSERT_NO_THROW(output_tensor_shared.data());
    float thr = 0.1f;
    ov::test::utils::compare(output_tensor_shared, output_tensor_regular, thr);
}

TEST_F(OVRemoteTensor_Test, NV12toBGR_buffer) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    const int height = 16;
    const int width = 16;

    // ------------------------------------------------------
    // Prepare input data
    ov::test::utils::InputGenerateData in_data;
    in_data.start_from = 0;
    in_data.range = 50;
    ov::Tensor fake_image_data_y = ov::test::utils::create_and_fill_tensor(ov::element::u8, {1, height, width, 1}, in_data);
    in_data.range = 256;
    ov::Tensor fake_image_data_uv = ov::test::utils::create_and_fill_tensor(ov::element::u8, {1, height / 2, width / 2, 2}, in_data);

    auto ie = ov::Core();

    auto fn_ptr_remote = ov::test::utils::make_conv_pool_relu({1, 3, height, width});

    using namespace ov::preprocess;
    auto p = PrePostProcessor(fn_ptr_remote);
    p.input().tensor().set_element_type(ov::element::u8)
                      .set_color_format(ColorFormat::NV12_TWO_PLANES, {"y", "uv"})
                      .set_memory_type(ov::intel_gpu::memory_type::buffer);
    p.input().preprocess().convert_color(ColorFormat::BGR);
    p.input().model().set_layout("NCHW");
    auto function = p.build();

    auto param_input_y = function->get_parameters().at(0);
    auto param_input_uv = function->get_parameters().at(1);
    auto output = function->get_results().at(0);

    // ------------------------------------------------------
    // inference using remote tensor
    auto ocl_instance = std::make_shared<OpenCL>();
    ocl_instance->_queue = cl::CommandQueue(ocl_instance->_context, ocl_instance->_device);

    auto in_size_y = ov::shape_size(param_input_y->get_output_shape(0)) * param_input_y->get_output_element_type(0).size();
    auto in_size_uv = ov::shape_size(param_input_uv->get_output_shape(0)) * param_input_uv->get_output_element_type(0).size();
    auto out_size = ov::shape_size(output->get_output_shape(0)) * output->get_output_element_type(0).size();

    cl_int err;
    cl::Buffer shared_input_y_buffer(ocl_instance->_context, CL_MEM_READ_WRITE, in_size_y, NULL, &err);
    cl::Buffer shared_input_uv_buffer(ocl_instance->_context, CL_MEM_READ_WRITE, in_size_uv, NULL, &err);
    cl::Buffer shared_output_buffer(ocl_instance->_context, CL_MEM_READ_WRITE, out_size, NULL, &err);

    auto remote_context = ov::intel_gpu::ocl::ClContext(ie, ocl_instance->_queue.get());
    auto exec_net_shared = ie.compile_model(function, remote_context);
    auto gpu_context = exec_net_shared.get_context().as<ov::intel_gpu::ocl::ClContext>();

    auto gpu_in_y_tensor = gpu_context.create_tensor(param_input_y->get_output_element_type(0), fake_image_data_y.get_shape(), shared_input_y_buffer);
    auto gpu_in_uv_tensor = gpu_context.create_tensor(param_input_uv->get_output_element_type(0), fake_image_data_uv.get_shape(), shared_input_uv_buffer);
    auto gpu_out_tensor = gpu_context.create_tensor(output->get_output_element_type(0), output->get_output_shape(0), shared_output_buffer);
    auto out_tensor = ov::test::utils::create_and_fill_tensor(output->get_output_element_type(0), output->get_output_shape(0));

    auto inf_req_shared = exec_net_shared.create_infer_request();
    inf_req_shared.set_tensor(param_input_y, gpu_in_y_tensor);
    inf_req_shared.set_tensor(param_input_uv, gpu_in_uv_tensor);
    inf_req_shared.set_tensor(output, gpu_out_tensor);

    void* buffer_y = fake_image_data_y.data();
    void* buffer_uv = fake_image_data_uv.data();
    ocl_instance->_queue.enqueueWriteBuffer(shared_input_y_buffer, false, 0, in_size_y, buffer_y);
    ocl_instance->_queue.enqueueWriteBuffer(shared_input_uv_buffer, false, 0, in_size_uv, buffer_uv);

    inf_req_shared.start_async();

    ocl_instance->_queue.enqueueReadBuffer(shared_output_buffer, false, 0, out_size, out_tensor.data(), nullptr, nullptr);
    ocl_instance->_queue.finish();

    // ------------------------------------------------------
    // regular inference
    auto exec_net_regular = ie.compile_model(function, ov::test::utils::DEVICE_GPU);
    auto inf_req_regular = exec_net_regular.create_infer_request();
    inf_req_regular.set_tensor(param_input_y, fake_image_data_y);
    inf_req_regular.set_tensor(param_input_uv, fake_image_data_uv);

    inf_req_regular.infer();
    auto output_tensor_regular = inf_req_regular.get_tensor(exec_net_regular.output());

    // ------------------------------------------------------
    // compare results
    ASSERT_EQ(output_tensor_regular.get_size(), out_tensor.get_size());
    OV_ASSERT_NO_THROW(output_tensor_regular.data());
    OV_ASSERT_NO_THROW(out_tensor.data());
    float thr = 0.1f;
    ov::test::utils::compare(out_tensor, output_tensor_regular, thr);
}

class OVRemoteTensorBatched_Test : public ov::test::TestsCommon, public testing::WithParamInterface<size_t> {
    void SetUp() override {
        if (!supports_ocl_remote_context()) {
            GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
        }
        num_batch = this->GetParam();
    };
public:
    static std::string getTestCaseName(const testing::TestParamInfo<std::size_t> &obj) {
        return "num_batch_" + std::to_string(obj.param);
    }

protected:
    size_t num_batch;
    std::vector<std::shared_ptr<ov::Model>> fn_ptrs;
};

TEST_P(OVRemoteTensorBatched_Test, NV12toBGR_image_single_plane) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    const int height = 16;
    const int width = 16;

    // ------------------------------------------------------
    // Prepare input data
    std::vector<ov::Tensor> fake_image_data_yuv;
    for (size_t i = 0; i < num_batch; i++) {
        ov::test::utils::InputGenerateData in_data;
        in_data.start_from = 0;
        in_data.range = 50;
        in_data.resolution = 1;
        in_data.seed = static_cast<int>(i);
        fake_image_data_yuv.push_back(ov::test::utils::create_and_fill_tensor(ov::element::u8, {1, height * 3 / 2, width, 1}, in_data));
    }

    auto ie = ov::Core();

    // ------------------------------------------------------
    // inference using remote tensor
    auto fn_ptr_remote = ov::test::utils::make_conv_pool_relu({num_batch, 3, height, width});

    using namespace ov::preprocess;
    auto p = PrePostProcessor(fn_ptr_remote);
    p.input().tensor().set_element_type(ov::element::u8)
                      .set_color_format(ColorFormat::NV12_SINGLE_PLANE)
                      .set_memory_type(ov::intel_gpu::memory_type::surface);
    p.input().preprocess().convert_color(ColorFormat::BGR);
    p.input().model().set_layout("NCHW");
    auto function = p.build();

    auto param_input_yuv = fn_ptr_remote->get_parameters().at(0);

    auto exec_net_b = ie.compile_model(function, ov::test::utils::DEVICE_GPU);
    auto inf_req_remote = exec_net_b.create_infer_request();

    auto cldnn_context = exec_net_b.get_context().as<ov::intel_gpu::ocl::ClContext>();
    cl_context ctx = cldnn_context.get();
    auto ocl_instance = std::make_shared<OpenCL>(ctx);
    cl_int err;

    std::vector<cl_mem> nv12_image_plane_yuv;
    std::vector<cl::Image2D> img_yuv;
    std::vector<ov::Tensor> tensor_remote_yuv;

    for (size_t i = 0; i < num_batch; ++i) {
        cl_image_format image_format;
        cl_image_desc image_desc = { 0 };
        image_format.image_channel_order = CL_R;
        image_format.image_channel_data_type = CL_UNORM_INT8;
        image_desc.image_type = CL_MEM_OBJECT_IMAGE2D;
        image_desc.image_width = width;
        image_desc.image_height = height * 3 / 2;
        nv12_image_plane_yuv.emplace_back(clCreateImage(ocl_instance->_context.get(), CL_MEM_READ_WRITE, &image_format, &image_desc, NULL, &err));
        ASSERT_EQ(err, 0);

        size_t origin[3] = { 0, 0, 0 };
        size_t yuv_region[3] = { (size_t)width, (size_t)height * 3 / 2, 1 };

        err = clEnqueueWriteImage(ocl_instance->_queue.get(), nv12_image_plane_yuv[i],
            true, origin, yuv_region, 0, 0, fake_image_data_yuv[i].data(), 0, NULL, NULL);
        ASSERT_EQ(err, 0);

        img_yuv.emplace_back(nv12_image_plane_yuv[i]);

        tensor_remote_yuv.emplace_back(cldnn_context.create_tensor(param_input_yuv->get_element_type(), fake_image_data_yuv[i].get_shape(), img_yuv[i]));
    }

    for (size_t i = 0; i < 5; ++i) {    // to test repeating set_tensors/infer functionality
        inf_req_remote.set_tensors(*param_input_yuv->output(0).get_tensor().get_names().begin(), tensor_remote_yuv);
        inf_req_remote.infer();
    }

    auto output_tensor_shared = inf_req_remote.get_tensor(function->get_results().at(0));
    OV_ASSERT_NO_THROW(output_tensor_shared.data());

    // ------------------------------------------------------
    // regular inference
    auto fn_ptr_regular = ov::test::utils::make_conv_pool_relu({1, 3, height, width});

    using namespace ov::preprocess;
    auto p_reg = PrePostProcessor(fn_ptr_regular);
    p_reg.input().tensor().set_element_type(ov::element::u8)
                          .set_color_format(ColorFormat::NV12_SINGLE_PLANE)
                          .set_memory_type(ov::intel_gpu::memory_type::buffer);
    p_reg.input().preprocess().convert_color(ColorFormat::BGR);
    p_reg.input().model().set_layout("NCHW");
    auto function_regular = p_reg.build();

    auto param_input_yuv_reg = fn_ptr_regular->get_parameters().at(0);

    auto exec_net_regular = ie.compile_model(function_regular, ov::test::utils::DEVICE_GPU);
    auto inf_req_regular = exec_net_regular.create_infer_request();

    for (size_t i = 0; i < num_batch; ++i) {
        inf_req_regular.set_tensor(param_input_yuv_reg, fake_image_data_yuv[i]);
        inf_req_regular.infer();
        auto output_tensor_regular = inf_req_regular.get_tensor(exec_net_regular.output());

        ASSERT_EQ(output_tensor_regular.get_size() * num_batch, output_tensor_shared.get_size());
        float thr = 0.1f;

        ov::test::utils::compare_raw_data(static_cast<float*>(output_tensor_shared.data()) + i * output_tensor_regular.get_size(),
                                                static_cast<float*>(output_tensor_regular.data()),
                                                output_tensor_regular.get_size(), thr);
    }
}

TEST_P(OVRemoteTensorBatched_Test, NV12toBGR_image_two_planes) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    const int height = 16;
    const int width = 16;

    // ------------------------------------------------------
    // Prepare input data
    std::vector<ov::Tensor> fake_image_data_y, fake_image_data_uv;
    for (size_t i = 0; i < num_batch; i++) {
        ov::test::utils::InputGenerateData in_data;
        in_data.start_from = 0;
        in_data.range = 50;
        in_data.resolution = 1;
        in_data.seed = static_cast<int>(i);
        fake_image_data_y.push_back(ov::test::utils::create_and_fill_tensor(ov::element::u8, {1, height, width, 1}, in_data));
        in_data.range = 256;
        fake_image_data_uv.push_back(ov::test::utils::create_and_fill_tensor(ov::element::u8, {1, height / 2, width / 2, 2}, in_data));
    }

    auto ie = ov::Core();

    // ------------------------------------------------------
    // inference using remote tensor
    auto fn_ptr_remote = ov::test::utils::make_conv_pool_relu({num_batch, 3, height, width});

    using namespace ov::preprocess;
    auto p = PrePostProcessor(fn_ptr_remote);
    p.input().tensor().set_element_type(ov::element::u8)
                      .set_color_format(ColorFormat::NV12_TWO_PLANES, {"y", "uv"})
                      .set_memory_type(ov::intel_gpu::memory_type::surface);
    p.input().preprocess().convert_color(ColorFormat::BGR);
    p.input().model().set_layout("NCHW");
    auto function = p.build();

    auto param_input_y = fn_ptr_remote->get_parameters().at(0);
    auto param_input_uv = fn_ptr_remote->get_parameters().at(1);

    auto exec_net_b = ie.compile_model(function, ov::test::utils::DEVICE_GPU);
    auto inf_req_remote = exec_net_b.create_infer_request();

    auto cldnn_context = exec_net_b.get_context().as<ov::intel_gpu::ocl::ClContext>();
    cl_context ctx = cldnn_context.get();
    auto ocl_instance = std::make_shared<OpenCL>(ctx);
    cl_int err;

    std::vector<cl_mem> nv12_image_plane_y, nv12_image_plane_uv;
    std::vector<cl::Image2D> img_y, img_uv;
    std::vector<ov::Tensor> tensor_remote_y, tensor_remote_uv;

    for (size_t i = 0; i < num_batch; ++i) {
        cl_image_format image_format;
        cl_image_desc image_desc = { 0 };
        image_format.image_channel_order = CL_R;
        image_format.image_channel_data_type = CL_UNORM_INT8;
        image_desc.image_type = CL_MEM_OBJECT_IMAGE2D;
        image_desc.image_width = width;
        image_desc.image_height = height;
        nv12_image_plane_y.emplace_back(clCreateImage(ocl_instance->_context.get(), CL_MEM_READ_WRITE, &image_format, &image_desc, NULL, &err));
        ASSERT_EQ(err, 0);

        image_format.image_channel_order = CL_RG;
        image_desc.image_width = width / 2;
        image_desc.image_height = height / 2;
        nv12_image_plane_uv.emplace_back(clCreateImage(ocl_instance->_context.get(), CL_MEM_READ_WRITE, &image_format, &image_desc, NULL, &err));
        ASSERT_EQ(err, 0);

        size_t origin[3] = { 0, 0, 0 };
        size_t y_region[3] = { (size_t)width, (size_t)height, 1 };
        size_t uv_region[3] = { (size_t)width / 2, (size_t)height / 2, 1 };

        err = clEnqueueWriteImage(ocl_instance->_queue.get(), nv12_image_plane_y[i],
            true, origin, y_region, 0, 0, fake_image_data_y[i].data(), 0, NULL, NULL);
        ASSERT_EQ(err, 0);

        err = clEnqueueWriteImage(ocl_instance->_queue.get(), nv12_image_plane_uv[i],
            true, origin, uv_region, 0, 0, fake_image_data_uv[i].data(), 0, NULL, NULL);
        ASSERT_EQ(err, 0);

        img_y.emplace_back(nv12_image_plane_y[i]);
        img_uv.emplace_back(nv12_image_plane_uv[i]);

        tensor_remote_y.emplace_back(cldnn_context.create_tensor(param_input_y->get_element_type(), fake_image_data_y[i].get_shape(), img_y[i]));
        tensor_remote_uv.emplace_back(cldnn_context.create_tensor(param_input_uv->get_element_type(), fake_image_data_uv[i].get_shape(), img_uv[i]));
    }

    for (size_t i = 0; i < 5; ++i) {    // to test repeating set_tensors/infer functionality
        inf_req_remote.set_tensors(*param_input_y->output(0).get_tensor().get_names().begin(), tensor_remote_y);
        inf_req_remote.set_tensors(*param_input_uv->output(0).get_tensor().get_names().begin(), tensor_remote_uv);

        inf_req_remote.infer();
    }

    auto output_tensor_shared = inf_req_remote.get_tensor(function->get_results().at(0));
    OV_ASSERT_NO_THROW(output_tensor_shared.data());

    // ------------------------------------------------------
    // regular inference
    auto fn_ptr_regular = ov::test::utils::make_conv_pool_relu({1, 3, height, width});

    using namespace ov::preprocess;
    auto p_reg = PrePostProcessor(fn_ptr_regular);
    p_reg.input().tensor().set_element_type(ov::element::u8)
                          .set_color_format(ColorFormat::NV12_TWO_PLANES, {"y", "uv"})
                          .set_memory_type(ov::intel_gpu::memory_type::buffer);
    p_reg.input().preprocess().convert_color(ColorFormat::BGR);
    p_reg.input().model().set_layout("NCHW");
    auto function_regular = p_reg.build();

    auto param_input_y_reg = fn_ptr_regular->get_parameters().at(0);
    auto param_input_uv_reg = fn_ptr_regular->get_parameters().at(1);

    auto exec_net_regular = ie.compile_model(function_regular, ov::test::utils::DEVICE_GPU);
    auto inf_req_regular = exec_net_regular.create_infer_request();

    for (size_t i = 0; i < num_batch; ++i) {
        inf_req_regular.set_tensor(param_input_y_reg, fake_image_data_y[i]);
        inf_req_regular.set_tensor(param_input_uv_reg, fake_image_data_uv[i]);
        inf_req_regular.infer();
        auto output_tensor_regular = inf_req_regular.get_tensor(exec_net_regular.output());

        ASSERT_EQ(output_tensor_regular.get_size() * num_batch, output_tensor_shared.get_size());
        float thr = 0.1f;

        ov::test::utils::compare_raw_data(static_cast<float*>(output_tensor_shared.data()) + i * output_tensor_regular.get_size(),
                                                static_cast<float*>(output_tensor_regular.data()),
                                                output_tensor_regular.get_size(), thr);
    }
}

TEST_P(OVRemoteTensorBatched_Test, NV12toGray) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    const int height = 8;
    const int width = 16;
    const int feature = 1;

    // ------------------------------------------------------
    // Prepare input data
    std::vector<ov::Tensor> fake_image;
    std::vector<ov::Tensor> fake_image_regular;
    for (size_t i = 0; i < num_batch; i++) {
        ov::test::utils::InputGenerateData in_data;
        in_data.start_from = 0;
        in_data.range = 50;
        in_data.resolution = 1;
        in_data.seed = static_cast<int>(i);
        auto tensor_image = ov::test::utils::create_and_fill_tensor(ov::element::u8, {1, height, width, feature}, in_data);
        auto tensor_regular = ov::test::utils::create_and_fill_tensor(ov::element::f32, {1, feature, height, width });
        auto image_ptr = static_cast<uint8_t*>(tensor_image.data());
        auto image_ptr_regular = static_cast<float*>(tensor_regular.data());
        // Apply NV12 (Surface) -> Gray conversion for regular blob
        for (size_t i = 0; i < tensor_image.get_size(); i++) {
            auto val = static_cast<float>(image_ptr[i]) / 255;
            val *= 296.82f;
            val += -18.624f;
            val = val < 0 ? 0 : val > 255 ? 255 : val;
            image_ptr_regular[i] = val;
        }
        fake_image.push_back(tensor_image);
        fake_image_regular.push_back(tensor_regular);
    }

    auto ie = ov::Core();

    // ------------------------------------------------------
    // inference using remote tensor
    auto fn_ptr_remote = ov::test::utils::make_conv_pool_relu({num_batch, feature, height, width});

    using namespace ov::preprocess;

    auto p = PrePostProcessor(fn_ptr_remote);
    p.input().tensor().set_element_type(ov::element::u8)
                      .set_layout("NHWC")
                      .set_memory_type(ov::intel_gpu::memory_type::surface);
    p.input().model().set_layout("NCHW");
    auto function = p.build();

    auto param_input_y = fn_ptr_remote->get_parameters().at(0);

    auto exec_net_b = ie.compile_model(function, ov::test::utils::DEVICE_GPU);
    auto inf_req_remote = exec_net_b.create_infer_request();

    auto cldnn_context = exec_net_b.get_context().as<ov::intel_gpu::ocl::ClContext>();
    cl_context ctx = cldnn_context.get();
    auto ocl_instance = std::make_shared<OpenCL>(ctx);
    cl_int err;

    std::vector<cl_mem> nv12_image_plane_y;
    std::vector<cl::Image2D> img_y;
    std::vector<ov::Tensor> tensor_remote_y;

    for (size_t i = 0; i < num_batch; ++i) {
        cl_image_format image_format;
        cl_image_desc image_desc = { 0 };
        image_format.image_channel_order = CL_R;
        image_format.image_channel_data_type = CL_UNORM_INT8;
        image_desc.image_type = CL_MEM_OBJECT_IMAGE2D;
        image_desc.image_width = width;
        image_desc.image_height = height;
        nv12_image_plane_y.emplace_back(clCreateImage(ocl_instance->_context.get(), CL_MEM_READ_WRITE, &image_format, &image_desc, NULL, &err));
        ASSERT_EQ(err, 0);

        size_t origin[3] = { 0, 0, 0 };
        size_t y_region[3] = { (size_t)width, (size_t)height, 1 };

        err = clEnqueueWriteImage(ocl_instance->_queue.get(), nv12_image_plane_y[i],
            true, origin, y_region, 0, 0, fake_image[i].data(), 0, NULL, NULL);
        ASSERT_EQ(err, 0);

        img_y.emplace_back(nv12_image_plane_y[i]);
        tensor_remote_y.emplace_back(cldnn_context.create_tensor(param_input_y->get_element_type(), fake_image[i].get_shape(), img_y[i]));
    }

    // to test repeating set_tensors/infer functionality
    for (size_t i = 0; i < 5; ++i) {
        inf_req_remote.set_tensors(*param_input_y->output(0).get_tensor().get_names().begin(), tensor_remote_y);
        inf_req_remote.infer();
    }

    auto output_tensor_shared = inf_req_remote.get_tensor(function->get_results().at(0));
    OV_ASSERT_NO_THROW(output_tensor_shared.data());

    // ------------------------------------------------------
    // regular inference
    auto fn_ptr_regular = ov::test::utils::make_conv_pool_relu({1, 1, height, width});

    auto p_reg = PrePostProcessor(fn_ptr_regular);
    p_reg.input().tensor().set_element_type(ov::element::f32)
                          .set_memory_type(ov::intel_gpu::memory_type::buffer);
    p_reg.input().model().set_layout("NHWC");
    auto function_regular = p_reg.build();

    auto param_input_y_reg = fn_ptr_regular->get_parameters().at(0);

    auto exec_net_regular = ie.compile_model(function_regular, ov::test::utils::DEVICE_GPU);
    auto inf_req_regular = exec_net_regular.create_infer_request();

    for (size_t i = 0; i < num_batch; ++i) {
        inf_req_regular.set_tensor(param_input_y_reg, fake_image_regular[i]);
        inf_req_regular.infer();
        auto output_tensor_regular = inf_req_regular.get_tensor(exec_net_regular.output());

        ASSERT_EQ(output_tensor_regular.get_size() * num_batch, output_tensor_shared.get_size());
        float thr = 0.1f;

        ov::test::utils::compare_raw_data(static_cast<float*>(output_tensor_shared.data()) + i * output_tensor_regular.get_size(),
                                                static_cast<float*>(output_tensor_regular.data()),
                                                output_tensor_regular.get_size(), thr);
    }
}

TEST_P(OVRemoteTensorBatched_Test, NV12toBGR_buffer) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    const int height = 16;
    const int width = 16;

    // ------------------------------------------------------
    // Prepare input data
    std::vector<ov::Tensor> fake_image_data_y, fake_image_data_uv;
    for (size_t i = 0; i < num_batch * 2; ++i) {
        ov::test::utils::InputGenerateData in_data;
        in_data.start_from = 0;
        in_data.range = 50;
        in_data.resolution = 1;
        in_data.seed = static_cast<int>(i);
        fake_image_data_y.push_back(ov::test::utils::create_and_fill_tensor(ov::element::u8, {1, height, width, 1}, in_data));
        in_data.range = 256;
        fake_image_data_uv.push_back(ov::test::utils::create_and_fill_tensor(ov::element::u8, {1, height / 2, width / 2, 2}, in_data));
    }

    auto ie = ov::Core();

    // ------------------------------------------------------
    // inference using remote tensor
    auto fn_ptr_remote = ov::test::utils::make_conv_pool_relu({num_batch, 3, height, width});

    using namespace ov::preprocess;
    auto p = PrePostProcessor(fn_ptr_remote);
    p.input().tensor().set_element_type(ov::element::u8)
                      .set_color_format(ColorFormat::NV12_TWO_PLANES, {"y", "uv"})
                      .set_memory_type(ov::intel_gpu::memory_type::buffer);
    p.input().preprocess().convert_color(ColorFormat::BGR);
    p.input().model().set_layout("NCHW");
    auto function = p.build();

    auto param_input_y = fn_ptr_remote->get_parameters().at(0);
    auto param_input_uv = fn_ptr_remote->get_parameters().at(1);
    auto output = function->get_results().at(0);

    auto ocl_instance = std::make_shared<OpenCL>();
    ocl_instance->_queue = cl::CommandQueue(ocl_instance->_context, ocl_instance->_device);
    cl_int err;

    auto in_size_y = ov::shape_size(param_input_y->get_output_shape(0)) * param_input_y->get_output_element_type(0).size();
    auto in_size_uv = ov::shape_size(param_input_uv->get_output_shape(0)) * param_input_uv->get_output_element_type(0).size();
    auto out_size = ov::shape_size(output->get_output_shape(0)) * output->get_output_element_type(0).size();

    auto remote_context = ov::intel_gpu::ocl::ClContext(ie, ocl_instance->_queue.get());
    auto exec_net_shared = ie.compile_model(function, remote_context);
    auto gpu_context = exec_net_shared.get_context().as<ov::intel_gpu::ocl::ClContext>();

    std::vector<cl::Buffer> shared_input_y_buffer, shared_input_uv_buffer;
    std::vector<ov::Tensor> gpu_in_y_tensor, gpu_in_uv_tensor;

    for (size_t i = 0; i < num_batch; ++i) {
        shared_input_y_buffer.emplace_back(cl::Buffer(ocl_instance->_context, CL_MEM_READ_WRITE, in_size_y, NULL, &err));
        shared_input_uv_buffer.emplace_back(cl::Buffer(ocl_instance->_context, CL_MEM_READ_WRITE, in_size_uv, NULL, &err));

        gpu_in_y_tensor.emplace_back(gpu_context.create_tensor(param_input_y->get_output_element_type(0),
                                                               fake_image_data_y[i].get_shape(),
                                                               shared_input_y_buffer[i]));
        gpu_in_uv_tensor.emplace_back(gpu_context.create_tensor(param_input_uv->get_output_element_type(0),
                                                                fake_image_data_uv[i].get_shape(),
                                                                shared_input_uv_buffer[i]));
    }
    cl::Buffer shared_output_buffer(ocl_instance->_context, CL_MEM_READ_WRITE, out_size, NULL, &err);
    auto gpu_out_tensor = gpu_context.create_tensor(output->get_output_element_type(0), output->get_output_shape(0), shared_output_buffer);
    auto out_tensor = ov::test::utils::create_and_fill_tensor(output->get_output_element_type(0), output->get_output_shape(0));

    auto inf_req_shared = exec_net_shared.create_infer_request();
    inf_req_shared.set_tensors(*param_input_y->output(0).get_tensor().get_names().begin(), gpu_in_y_tensor);
    inf_req_shared.set_tensors(*param_input_uv->output(0).get_tensor().get_names().begin(), gpu_in_uv_tensor);
    inf_req_shared.set_tensor(output, gpu_out_tensor);

    for (size_t i = 0; i < num_batch; ++i) {
        void* buffer_y = fake_image_data_y[i].data();
        void* buffer_uv = fake_image_data_uv[i].data();

        ocl_instance->_queue.enqueueWriteBuffer(shared_input_y_buffer[i], false, 0, in_size_y, buffer_y);
        ocl_instance->_queue.enqueueWriteBuffer(shared_input_uv_buffer[i], false, 0, in_size_uv, buffer_uv);
    }

    inf_req_shared.start_async();
    ocl_instance->_queue.enqueueReadBuffer(shared_output_buffer, false, 0, out_size, out_tensor.data(), nullptr, nullptr);
    ocl_instance->_queue.finish();
    OV_ASSERT_NO_THROW(out_tensor.data());

    // ------------------------------------------------------
    // inference using the same InferRequest but with new data
    inf_req_shared.wait();

    std::vector<cl::Buffer> shared_input_y_buffer_new, shared_input_uv_buffer_new;
    std::vector<ov::Tensor> gpu_in_y_tensor_new, gpu_in_uv_tensor_new;
    for (size_t i = 0; i < num_batch; ++i) {
        shared_input_y_buffer_new.emplace_back(cl::Buffer(ocl_instance->_context, CL_MEM_READ_WRITE, in_size_y, NULL, &err));
        shared_input_uv_buffer_new.emplace_back(cl::Buffer(ocl_instance->_context, CL_MEM_READ_WRITE, in_size_uv, NULL, &err));

        gpu_in_y_tensor_new.emplace_back(gpu_context.create_tensor(param_input_y->get_output_element_type(0),
                                                                   fake_image_data_y[i + num_batch].get_shape(),
                                                                   shared_input_y_buffer_new[i]));
        gpu_in_uv_tensor_new.emplace_back(gpu_context.create_tensor(param_input_uv->get_output_element_type(0),
                                                                    fake_image_data_uv[i + num_batch].get_shape(),
                                                                    shared_input_uv_buffer_new[i]));
    }
    cl::Buffer shared_output_buffer_new(ocl_instance->_context, CL_MEM_READ_WRITE, out_size, NULL, &err);
    auto gpu_out_tensor_new = gpu_context.create_tensor(output->get_output_element_type(0), output->get_output_shape(0), shared_output_buffer_new);
    auto out_tensor_new = ov::test::utils::create_and_fill_tensor(output->get_output_element_type(0), output->get_output_shape(0));

    inf_req_shared.set_tensors(*param_input_y->output(0).get_tensor().get_names().begin(), gpu_in_y_tensor_new);
    inf_req_shared.set_tensors(*param_input_uv->output(0).get_tensor().get_names().begin(), gpu_in_uv_tensor_new);
    inf_req_shared.set_tensor(output, gpu_out_tensor_new);

    for (size_t i = 0; i < num_batch; ++i) {
        void* buffer_y = fake_image_data_y[i + num_batch].data();
        void* buffer_uv = fake_image_data_uv[i + num_batch].data();

        ocl_instance->_queue.enqueueWriteBuffer(shared_input_y_buffer_new[i], false, 0, in_size_y, buffer_y);
        ocl_instance->_queue.enqueueWriteBuffer(shared_input_uv_buffer_new[i], false, 0, in_size_uv, buffer_uv);
    }
    inf_req_shared.start_async();
    ocl_instance->_queue.enqueueReadBuffer(shared_output_buffer_new, false, 0, out_size, out_tensor_new.data(), nullptr, nullptr);
    ocl_instance->_queue.finish();
    OV_ASSERT_NO_THROW(out_tensor_new.data());

    // ------------------------------------------------------
    // regular inference
    auto fn_ptr_regular = ov::test::utils::make_conv_pool_relu({1, 3, height, width});

    using namespace ov::preprocess;
    auto p_reg = PrePostProcessor(fn_ptr_regular);
    p_reg.input().tensor().set_element_type(ov::element::u8)
                          .set_color_format(ColorFormat::NV12_TWO_PLANES, {"y", "uv"})
                          .set_memory_type(ov::intel_gpu::memory_type::buffer);
    p_reg.input().preprocess().convert_color(ColorFormat::BGR);
    p_reg.input().model().set_layout("NCHW");
    auto function_regular = p_reg.build();

    auto param_input_y_reg = fn_ptr_regular->get_parameters().at(0);
    auto param_input_uv_reg = fn_ptr_regular->get_parameters().at(1);

    auto exec_net_regular = ie.compile_model(function_regular, ov::test::utils::DEVICE_GPU);
    auto inf_req_regular = exec_net_regular.create_infer_request();

    for (size_t i = 0; i < num_batch; ++i) {
        inf_req_regular.set_tensor(param_input_y_reg, fake_image_data_y[i + num_batch]);
        inf_req_regular.set_tensor(param_input_uv_reg, fake_image_data_uv[i + num_batch]);
        inf_req_regular.infer();
        auto output_tensor_regular = inf_req_regular.get_tensor(exec_net_regular.output());

        ASSERT_EQ(output_tensor_regular.get_size() * num_batch, out_tensor_new.get_size());
        float thr = 0.1f;

        ov::test::utils::compare_raw_data(static_cast<float*>(out_tensor_new.data()) + i * output_tensor_regular.get_size(),
                                          static_cast<float*>(output_tensor_regular.data()),
                                          output_tensor_regular.get_size(), thr);
    }
}

const std::vector<size_t> num_batches{ 1, 2, 4 };
INSTANTIATE_TEST_SUITE_P(smoke_RemoteTensor, OVRemoteTensorBatched_Test, ::testing::ValuesIn(num_batches), OVRemoteTensorBatched_Test::getTestCaseName);

static void check_contexts_are_same(const ov::RemoteContext& c1, const ov::RemoteContext& c2) {
    ASSERT_EQ(c1.get_device_name(), c2.get_device_name());

    // If we support other context type this check must be replaced
    ASSERT_TRUE(c1.is<ov::intel_gpu::ocl::ClContext>());
    ASSERT_TRUE(c2.is<ov::intel_gpu::ocl::ClContext>());

    auto c1_casted = c1.as<ov::intel_gpu::ocl::ClContext>();
    auto c2_casted = c2.as<ov::intel_gpu::ocl::ClContext>();

    ASSERT_EQ(c1_casted.get(), c2_casted.get());
}

TEST(OVRemoteContextGPU, smoke_CustomContextDeviceNames) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    if (!supports_ocl_remote_context()) {
        GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
    }
    auto core = ov::Core();
    std::vector<std::string> gpuDevices;
    std::vector<std::string> availableDevices = core.get_available_devices();

    std::for_each(availableDevices.begin(), availableDevices.end(), [&](const std::string& device){
        if (device.find(ov::test::utils::DEVICE_GPU) != std::string::npos)
            gpuDevices.push_back(device);
    });

    for (size_t i = 0; i < gpuDevices.size(); i++) {
        auto device_name = "GPU." + std::to_string(i);
        auto ctx = core.get_default_context(device_name).as<ov::intel_gpu::ocl::ClContext>();
        cl::Context original_ctx_handle = ctx;
        std::vector<cl::Device> devices = original_ctx_handle.getInfo<CL_CONTEXT_DEVICES>();
        cl::Context new_ctx_handle(devices);
        ASSERT_NE(new_ctx_handle.get(), original_ctx_handle.get());
        auto remote_context = ov::intel_gpu::ocl::ClContext(core, new_ctx_handle.get(), 0);
        ASSERT_EQ(remote_context.get_device_name(), device_name);

        // Check that ctx_device_id doesn't impact device name reported by context
        cl::Context new_ctx_handle_md({devices.front(), devices.front()});
        ASSERT_NE(original_ctx_handle.get(), new_ctx_handle_md.get());
        auto remote_context0 = ov::intel_gpu::ocl::ClContext(core, new_ctx_handle_md.get(), 0);
        auto remote_context1 = ov::intel_gpu::ocl::ClContext(core, new_ctx_handle_md.get(), 1);
        ASSERT_EQ(remote_context0.get_device_name(), device_name);
        ASSERT_EQ(remote_context1.get_device_name(), device_name);
    }
}

TEST(OVRemoteContextGPU, smoke_CantCreateContextForNullHandle) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    if (!supports_ocl_remote_context()) {
        GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
    }
    auto core = ov::Core();
    OV_EXPECT_THROW(ov::intel_gpu::ocl::ClContext(core, nullptr, 0), ov::Exception, HasSubstr("Can't create shared OCL context as user handle is nullptr!"));
}

TEST(OVRemoteContextGPU, smoke_RemoteContextPerDevice) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    if (!supports_ocl_remote_context()) {
        GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
    }
    auto core = ov::Core();
    std::vector<std::string> gpuDevices;
    std::vector<std::string> availableDevices = core.get_available_devices();

    std::for_each(availableDevices.begin(), availableDevices.end(), [&](const std::string& device){
        if (device.find(ov::test::utils::DEVICE_GPU) != std::string::npos)
            gpuDevices.push_back(device);
    });

    if (gpuDevices.size() < 2)
        GTEST_SKIP();

    const auto gpuDeviceFirst = gpuDevices[0];
    const auto gpuDeviceSecond = gpuDevices[1];

    auto defaultContextFirst = core.get_default_context(gpuDeviceFirst);
    auto defaultContextSecond = core.get_default_context(gpuDeviceSecond);

    // Check devices names
    ASSERT_EQ(defaultContextFirst.get_device_name(), gpuDeviceFirst);
    ASSERT_EQ(defaultContextSecond.get_device_name(), gpuDeviceSecond);
}

TEST(OVRemoteContextGPU, smoke_RemoteContextCaching) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    if (!supports_ocl_remote_context()) {
        GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
    }
    auto core = ov::Core();
    std::vector<std::string> gpuDevices;
    std::vector<std::string> availableDevices = core.get_available_devices();

    std::for_each(availableDevices.begin(), availableDevices.end(), [&](const std::string& device){
        if (device.find(ov::test::utils::DEVICE_GPU) != std::string::npos)
            gpuDevices.push_back(device);
    });

    if (gpuDevices.size() < 2)
        GTEST_SKIP();

    const auto gpuDeviceFirst = gpuDevices[0];
    const auto gpuDeviceSecond = gpuDevices[1];
    auto model = ov::test::utils::make_convert_transpose();

    auto compiledModelFirst = core.compile_model(model, gpuDeviceFirst);
    auto compiledModelSecond = core.compile_model(model, gpuDeviceSecond);

    auto compiledModelFirstContext = compiledModelFirst.get_context().as<ov::intel_gpu::ocl::ClContext>();
    auto compiledModelSecondContext = compiledModelSecond.get_context().as<ov::intel_gpu::ocl::ClContext>();

    auto defaultContextFirst = core.get_default_context(gpuDeviceFirst).as<ov::intel_gpu::ocl::ClContext>();
    // Check devices names
    ASSERT_EQ(defaultContextFirst.get_device_name(), gpuDeviceFirst);
    check_contexts_are_same(compiledModelFirstContext, defaultContextFirst);

    auto defaultContextSecond = core.get_default_context(gpuDeviceSecond).as<ov::intel_gpu::ocl::ClContext>();
    // Check devices names
    ASSERT_EQ(defaultContextSecond.get_device_name(), gpuDeviceSecond);
    // Check underlying OpenCL context handles
    ASSERT_EQ(compiledModelSecondContext.get(), compiledModelSecondContext.get());

    // Expect different contexts for different devices
    ASSERT_NE(compiledModelFirstContext.get(), compiledModelSecondContext.get());
}

TEST(OVRemoteContextGPU, smoke_RemoteContextSingleDevice) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    if (!supports_ocl_remote_context()) {
        GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
    }
    auto core = ov::Core();

    auto default_ctx = core.get_default_context(ov::test::utils::DEVICE_GPU).as<ov::intel_gpu::ocl::ClContext>();

    // Same context returned for multple calls
    check_contexts_are_same(default_ctx, core.get_default_context(ov::test::utils::DEVICE_GPU));

    // Set some properties which could impact engine config and check context again
    core.set_property(ov::test::utils::DEVICE_GPU, ov::streams::num(2));
    core.set_property(ov::test::utils::DEVICE_GPU, ov::intel_gpu::hint::queue_throttle(ov::intel_gpu::hint::ThrottleLevel::LOW));
    core.set_property(ov::test::utils::DEVICE_GPU, ov::enable_profiling(true));
    check_contexts_are_same(default_ctx,  core.get_default_context(ov::test::utils::DEVICE_GPU));

    // Ensure compiled model uses default context too
    auto model = ov::test::utils::make_convert_transpose();
    auto compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU);
    check_contexts_are_same(default_ctx, compiled_model.get_context());
    ASSERT_EQ(2, compiled_model.get_property(ov::streams::num));

    auto ocl_instance = std::make_shared<OpenCL>();
    cl::Context default_ctx_handle = default_ctx;
    auto default_devices = default_ctx_handle.getInfo<CL_CONTEXT_DEVICES>();
    ASSERT_EQ(default_devices.size(), 1);
    cl::Device default_device_handle(default_devices[0]);
    // OCL instance looks for intel GPUs, so skip this part if ov::test::utils::DEVICE_GPU points to GPU from other vendor
    if (default_device_handle.getInfo<CL_DEVICE_VENDOR_ID>() == 0x8086) {
        ov::intel_gpu::ocl::ClContext custom_ctx(core, ocl_instance->_queue.get());
        auto compiled_model_custom_ctx = core.compile_model(model, custom_ctx, ov::streams::num(1));
        auto model_ctx = compiled_model_custom_ctx.get_context().as<ov::intel_gpu::ocl::ClContext>();

        // Check that compiled model uses custom context
        check_contexts_are_same(custom_ctx, model_ctx);
        ASSERT_EQ(1, compiled_model_custom_ctx.get_property(ov::streams::num));

        // Check that handle differs in default context and compiled model created with custom ctx
        ASSERT_NE(default_ctx.get(), model_ctx.get());

        // Check that default ctx is untouched
        check_contexts_are_same(default_ctx, core.get_default_context(ov::test::utils::DEVICE_GPU));
    }
}

TEST(OVRemoteContextGPU, smoke_RemoteTensorSetShape) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    if (!supports_ocl_remote_context()) {
        GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
    }
    auto core = ov::Core();
    auto context = core.get_default_context(ov::test::utils::DEVICE_GPU);

    auto remote_tensor = context.create_tensor(ov::element::f32, ov::Shape{1, 2, 3, 4});

    OV_ASSERT_NO_THROW(remote_tensor.set_shape({2, 3, 4, 5}));
    OV_ASSERT_NO_THROW(remote_tensor.set_shape({1, 3, 4, 5}));
    OV_ASSERT_NO_THROW(remote_tensor.set_shape({3, 3, 4, 5}));
}

TEST(RemoteTensor, smoke_CopyToEmptyTensor) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    if (!supports_ocl_remote_context()) {
        GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
    }
    auto core = ov::Core();
    auto context = core.get_default_context(ov::test::utils::DEVICE_GPU);

    auto empty_remote_tensor = ov::RemoteTensor();
    auto remote_tensor = context.create_tensor(ov::element::f32, ov::Shape{1, 2, 3, 4});

    OV_EXPECT_THROW_HAS_SUBSTRING(empty_remote_tensor.copy_to(remote_tensor),
                                  ov::Exception,
                                  "Check '_impl != nullptr' failed");
}

TEST(RemoteTensor, smoke_CopyScalar) {
    ov::Core core;
    auto context = core.get_default_context(ov::test::utils::DEVICE_GPU);
    const ov::Shape scalar_shape{};
    constexpr float expected = 3.25f;
    if (!supports_ocl_remote_context()) {
        GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
    }

    ov::Tensor input(ov::element::f32, scalar_shape);
    *input.data<float>() = expected;
    ov::Tensor output(ov::element::f32, scalar_shape);
    *output.data<float>() = 0.0f;

    auto remote = context.create_tensor(ov::element::f32, scalar_shape);
    auto peer = context.create_tensor(ov::element::f32, scalar_shape);
    remote.copy_from(input);
    remote.copy_to(peer);
    peer.copy_to(output);

    ASSERT_EQ(output.get_shape(), scalar_shape);
    EXPECT_FLOAT_EQ(*output.data<float>(), expected);
}

using SubByteTensorParams = std::tuple<ov::element::Type, ov::Shape>;

struct RemoteTensorSubByteStrides : ::testing::TestWithParam<SubByteTensorParams> {
    void SetUp() override {
        if (!supports_ocl_remote_context()) {
            GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
        }
    }
    static std::string getTestCaseName(const ::testing::TestParamInfo<SubByteTensorParams>& obj) {
        const auto& [et, shape] = obj.param;
        std::ostringstream name;
        name << et;
        for (const auto dim : shape)
            name << "_" << dim;
        return name.str();
    }
};

TEST_P(RemoteTensorSubByteStrides, smoke_StridesAndCopy) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    const auto& [et, shape] = GetParam();
    auto core = ov::Core();
    auto context = core.get_default_context(ov::test::utils::DEVICE_GPU);
    const auto is_byte_aligned = (shape.back() * et.bitwidth()) % 8 == 0;

    auto remote_tensor = context.create_tensor(et, shape);
    auto host_tensor = context.create_host_tensor(et, shape);
    EXPECT_TRUE(remote_tensor.is_continuous());
    EXPECT_TRUE(host_tensor.is_continuous());

    if (is_byte_aligned) {
        const auto expected_strides = ov::Tensor(et, shape).get_strides();
        EXPECT_EQ(remote_tensor.get_strides(), expected_strides);
        EXPECT_EQ(host_tensor.get_strides(), expected_strides);
    } else {
        EXPECT_TRUE(remote_tensor.get_strides().empty());
        EXPECT_TRUE(host_tensor.get_strides().empty());
    }

    auto* src = static_cast<uint8_t*>(host_tensor.data());
    for (size_t i = 0; i < host_tensor.get_byte_size(); ++i)
        src[i] = static_cast<uint8_t>(i * 7 + 3);

    ov::Tensor dst(et, shape);
    OV_ASSERT_NO_THROW(host_tensor.copy_to(dst));
    ASSERT_EQ(dst.get_byte_size(), host_tensor.get_byte_size());
    EXPECT_EQ(0, std::memcmp(dst.data(), host_tensor.data(), dst.get_byte_size()));

    ov::Tensor result(et, shape);
    OV_ASSERT_NO_THROW(host_tensor.copy_to(remote_tensor));
    OV_ASSERT_NO_THROW(remote_tensor.copy_to(result));
    EXPECT_EQ(0, std::memcmp(result.data(), host_tensor.data(), result.get_byte_size()));
}

INSTANTIATE_TEST_SUITE_P(smoke_RemoteTensorSubByteStrides,
                         RemoteTensorSubByteStrides,
                         ::testing::Combine(::testing::Values(ov::element::u1, ov::element::u2, ov::element::u4, ov::element::i4),
                                            ::testing::Values(ov::Shape{16}, ov::Shape{2, 3, 8}, ov::Shape{1, 4, 32}, ov::Shape{3, 5})),
                         RemoteTensorSubByteStrides::getTestCaseName);

TEST(RemoteTensor, smoke_EmptyRoiTensor) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    if (!supports_ocl_remote_context()) {
        GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
    }

    auto empty_remote_tensor = ov::RemoteTensor();

    OV_EXPECT_THROW_HAS_SUBSTRING(ov::RemoteTensor(empty_remote_tensor, ov::Coordinate{}, ov::Coordinate{}),
                                  ov::Exception,
                                  "Cannot create RoiRemoteTensor on top of empty tensor");
}

class RemoteTensorCopy : public testing::Test {
protected:
    void SetUp() override {
        if (m_core.get_property(ov::test::utils::DEVICE_GPU, "GPU_RUNTIME_TYPE").as<std::string>() == "SYCL") {
            GTEST_SKIP() << "Remote tensors are unavailable with the SYCL runtime";
        }
    }

    ov::Core m_core;
};

TEST_F(RemoteTensorCopy, smoke_RejectRoiCopyToInsufficientShape) {
    auto context = m_core.get_default_context(ov::test::utils::DEVICE_GPU);
    const auto type = ov::element::u8;
    const ov::Shape shape{2, 4};
    std::vector<uint8_t> input{11, 22, 33, 44, 55, 66, 77, 88};
    auto source = context.create_tensor(type, shape);
    source.copy_from(ov::Tensor(type, shape, input.data()));
    ov::RemoteTensor roi(source, {0, 1}, {2, 3});

    const std::vector<uint8_t> initial(8, 99);
    auto output = initial;
    // Keep enough backing storage while testing rejection of the logical shape.
    ov::Tensor smaller(type, {2, 1}, output.data());
    OV_EXPECT_THROW_HAS_SUBSTRING(roi.copy_to(smaller), ov::Exception, "does not fit destination tensor shape");
    EXPECT_EQ(output, initial);

    ov::Tensor larger(type, shape, output.data());
    roi.copy_to(larger);
    EXPECT_EQ(larger.get_shape(), shape);
    EXPECT_EQ(output, (std::vector<uint8_t>{22, 33, 99, 99, 66, 77, 99, 99}));

    ov::Tensor multi_batch(type, {2, 2, 2}, output.data());
    OV_EXPECT_THROW_HAS_SUBSTRING(roi.copy_to(multi_batch), ov::Exception, "does not fit destination tensor shape");

    const ov::Shape expanded_shape{1, 2, 2};
    std::vector<uint8_t> expanded_output(4);
    ov::Tensor expanded(type, expanded_shape, expanded_output.data());
    roi.copy_to(expanded);
    EXPECT_EQ(expanded.get_shape(), expanded_shape);
    EXPECT_EQ(expanded_output, (std::vector<uint8_t>{22, 33, 66, 77}));

    roi.set_shape(expanded_shape);
    std::fill(expanded_output.begin(), expanded_output.end(), 0);
    ov::Tensor unexpanded(type, {2, 2}, expanded_output.data());
    roi.copy_to(unexpanded);
    EXPECT_EQ(unexpanded.get_shape(), (ov::Shape{2, 2}));
    EXPECT_EQ(expanded_output, (std::vector<uint8_t>{22, 33, 66, 77}));
}

TEST_F(RemoteTensorCopy, smoke_CopyRoiToRemoteWithLeadingSingleton) {
    auto context = m_core.get_default_context(ov::test::utils::DEVICE_GPU);
    const auto type = ov::element::f32;
    const ov::Shape owner_shape{2, 4};
    std::vector<float> input{1.25f, 2.5f, 3.75f, 4.5f, 5.25f, 6.5f, 7.75f, 8.5f};
    auto owner = context.create_tensor(type, owner_shape);
    owner.copy_from(ov::Tensor(type, owner_shape, input.data()));
    ov::RemoteTensor roi(owner, {0, 1}, {2, 3});

    const ov::Shape destination_shape{1, 2, 3};
    const std::vector<float> expected{2.5f, 3.75f, -1.0f, 6.5f, 7.75f, -1.0f};
    auto destination = context.create_tensor(type, destination_shape);
    std::vector<float> output(6, -1.0f);
    ov::Tensor host(type, destination_shape, output.data());
    destination.copy_from(host);
    roi.copy_to(destination);
    EXPECT_EQ(destination.get_shape(), destination_shape);
    destination.copy_to(host);
    EXPECT_EQ(output, expected);

    roi.set_shape({1, 2, 2});
    const ov::Shape unexpanded_shape{2, 3};
    auto unexpanded = context.create_tensor(type, unexpanded_shape);
    std::fill(output.begin(), output.end(), -1.0f);
    ov::Tensor unexpanded_host(type, unexpanded_shape, output.data());
    unexpanded.copy_from(unexpanded_host);
    roi.copy_to(unexpanded);
    EXPECT_EQ(unexpanded.get_shape(), unexpanded_shape);
    unexpanded.copy_to(unexpanded_host);
    EXPECT_EQ(output, expected);
}

TEST_F(RemoteTensorCopy, smoke_CopyRoiWithStridedHostTensor) {
    auto context = m_core.get_default_context(ov::test::utils::DEVICE_GPU);
    const auto type = ov::element::u8;
    const ov::Shape shape{2, 2};
    const ov::Strides host_strides{4, 2};
    const ov::Shape owner_shape{2, 4};
    std::vector<uint8_t> initial(8);
    auto owner = context.create_tensor(type, owner_shape);
    owner.copy_from(ov::Tensor(type, owner_shape, initial.data()));
    ov::RemoteTensor roi(owner, {0, 1}, {2, 3});

    std::vector<uint8_t> strided_input{11, 99, 13, 99, 21, 99, 23, 99};
    roi.copy_from(ov::Tensor(type, shape, strided_input.data(), host_strides));
    std::vector<uint8_t> dense_output(4);
    ov::Tensor dense(type, shape, dense_output.data());
    roi.copy_to(dense);
    EXPECT_EQ(dense_output, (std::vector<uint8_t>{11, 13, 21, 23}));

    std::vector<uint8_t> dense_input{31, 33, 41, 43};
    roi.copy_from(ov::Tensor(type, shape, dense_input.data()));
    std::vector<uint8_t> strided_output(8, 99);
    ov::Tensor strided(type, shape, strided_output.data(), host_strides);
    roi.copy_to(strided);
    EXPECT_EQ(strided_output, (std::vector<uint8_t>{31, 99, 33, 99, 41, 99, 43, 99}));
}

TEST_F(RemoteTensorCopy, smoke_CopyPackedRowsWithHostStride) {
    auto context = m_core.get_default_context(ov::test::utils::DEVICE_GPU);
    const auto type = ov::element::u4;
    const ov::Shape shape{2, 4};
    const ov::Strides host_strides{3, 1};
    auto remote = context.create_tensor(type, shape);

    std::vector<uint8_t> strided_input{0x12, 0x34, 0x99, 0x56, 0x78, 0x99};
    remote.copy_from(ov::Tensor(type, shape, strided_input.data(), host_strides));
    std::vector<uint8_t> dense_output(4);
    ov::Tensor dense(type, shape, dense_output.data());
    remote.copy_to(dense);
    EXPECT_EQ(dense_output, (std::vector<uint8_t>{0x12, 0x34, 0x56, 0x78}));

    std::vector<uint8_t> dense_input{0x87, 0x65, 0x43, 0x21};
    remote.copy_from(ov::Tensor(type, shape, dense_input.data()));
    std::vector<uint8_t> strided_output(6, 0x99);
    ov::Tensor strided(type, shape, strided_output.data(), host_strides);
    remote.copy_to(strided);
    EXPECT_EQ(strided_output, (std::vector<uint8_t>{0x87, 0x65, 0x99, 0x43, 0x21, 0x99}));
}

TEST_F(RemoteTensorCopy, smoke_RejectPackedRemoteRoiCopies) {
    auto context = m_core.get_default_context(ov::test::utils::DEVICE_GPU);
    auto owner = context.create_tensor(ov::element::u4, {3, 4});
    ov::RemoteTensor roi(owner, {1, 0}, {2, 4});
    ov::Tensor host(ov::element::u4, roi.get_shape());
    OV_EXPECT_THROW_HAS_SUBSTRING(roi.copy_to(host), ov::Exception, "ROI copy is not supported for sub-byte element type");
    OV_EXPECT_THROW_HAS_SUBSTRING(roi.copy_from(host), ov::Exception, "ROI copy is not supported for sub-byte element type");
}

TEST_F(RemoteTensorCopy, smoke_CopyEmptyRoiWithoutHostBuffer) {
    auto context = m_core.get_default_context(ov::test::utils::DEVICE_GPU);
    const auto type = ov::element::u8;
    const ov::Shape shape{2, 2};
    std::vector<uint8_t> initial{11, 13, 21, 23};
    auto owner = context.create_tensor(type, shape);
    owner.copy_from(ov::Tensor(type, shape, initial.data()));
    ov::RemoteTensor roi(owner, {0, 1}, {2, 1});

    ov::Tensor empty_host(type, {2, 0}, static_cast<void*>(nullptr));
    EXPECT_NO_THROW(roi.copy_from(empty_host));
    EXPECT_NO_THROW(roi.copy_to(empty_host));

    std::vector<uint8_t> output(4);
    ov::Tensor host(type, shape, output.data());
    owner.copy_to(host);
    EXPECT_EQ(output, initial);
}

TEST_F(RemoteTensorCopy, smoke_CopyEmptyTensorWithoutHostBuffer) {
    auto context = m_core.get_default_context(ov::test::utils::DEVICE_GPU);
    const auto type = ov::element::f32;
    const ov::Shape shape{2, 0, 3};
    auto remote = context.create_tensor(type, shape);
    ov::Tensor host(type, shape, static_cast<void*>(nullptr));
    ASSERT_EQ(host.get_size(), 0);
    EXPECT_NO_THROW(remote.copy_to(host));
    EXPECT_NO_THROW(remote.copy_from(host));
    EXPECT_EQ(remote.get_shape(), shape);
    EXPECT_EQ(host.get_shape(), shape);
}

struct TestParams {
    ov::Shape src_shape;
    ov::Shape dst_shape;
    ov::Coordinate begin;
    ov::Coordinate end;
};

struct RemoteTensor : ::testing::TestWithParam<std::tuple<ov::element::Type, RemoteTensorSharingType, TestParams>> {
    void SetUp() override {
        if (!supports_ocl_remote_context()) {
            GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
        }
    }
};

namespace {
template <class T>
std::vector<T> fill_data(const ov::Tensor& tensor) {
    std::vector<T> actual;
    const T* data = tensor.data<T>();
    auto strides = tensor.get_strides();
    for (auto&& c : ov::CoordinateTransformBasic{tensor.get_shape()}) {
        size_t offset = 0;
        for (size_t i = 0; i < strides.size(); i++)
            offset += c[i] * strides[i];
        actual.emplace_back(*(data + offset / tensor.get_element_type().size()));
    }
    return actual;
}

template <class T>
void compare_data(const ov::Tensor& src, const ov::Tensor& dst) {
    auto source_vec = fill_data<T>(src);
    auto dest_vec = fill_data<T>(dst);

    ASSERT_EQ(source_vec.size(), dest_vec.size());

    for (size_t i = 0; i < source_vec.size(); i++) {
        ASSERT_EQ(source_vec[i], dest_vec[i]);
    }
}

template <ov::element::Type_t ET, typename T = typename ov::element_type_traits<ET>::value_type>
void init_tensor(ov::Tensor& tensor) {
    const auto origPtr = tensor.data<T>();
    ASSERT_NE(nullptr, origPtr);
    for (size_t i = 0; i < tensor.get_size(); ++i) {
        origPtr[i] = static_cast<T>(i);
    }
}

void init_tensor(ov::Tensor& tensor) {
    switch (tensor.get_element_type()) {
    case ov::element::f32:
        init_tensor<ov::element::f32>(tensor);
        break;
    case ov::element::u8:
        init_tensor<ov::element::u8>(tensor);
        break;
    default:
        OPENVINO_THROW("Unsupported data type");
    }
}

void compare_tensors(const ov::Tensor& src, const ov::Tensor& dst) {
    ASSERT_EQ(src.get_byte_size(), dst.get_byte_size());
    ASSERT_EQ(src.get_size(), dst.get_size());
    ASSERT_EQ(src.get_element_type(), dst.get_element_type());
    switch (src.get_element_type()) {
    case ov::element::f32:
        compare_data<ov::element_type_traits<ov::element::f32>::value_type>(src, dst);
        break;
    case ov::element::u8:
        compare_data<ov::element_type_traits<ov::element::u8>::value_type>(src, dst);
        break;
    default:
        OPENVINO_THROW("Unsupported data type");
    }
}

ov::RemoteTensor create_tensor(ov::intel_gpu::ocl::ClContext context,
                               RemoteTensorSharingType sharing_type,
                               const ov::element::Type& type,
                               const ov::Shape& shape) {
    switch (sharing_type) {
        case RemoteTensorSharingType::PLUGIN_CL_TENSOR:
            return context.create_tensor(type, shape);
        case RemoteTensorSharingType::PLUGIN_USM_HOST_TENSOR:
        case RemoteTensorSharingType::PLUGIN_HOST_TENSOR:
            return context.create_usm_host_tensor(type, shape);
        case  RemoteTensorSharingType::PLUGIN_USM_DEVICE_TENSOR:
            return context.create_usm_device_tensor(type, shape);
        default:
            OPENVINO_THROW("Unsupported tensor allocation type");
    }
}
}  // namespace

using RemoteTensorStridedCopy = testing::TestWithParam<RemoteTensorSharingType>;

TEST_P(RemoteTensorStridedCopy, smoke_FloatRoiWithStridedHostTensor) {
    if (!supports_ocl_remote_context()) {
        GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
    }

    ov::Core core;
    auto context = core.get_default_context(ov::test::utils::DEVICE_GPU).as<ov::intel_gpu::ocl::ClContext>();
    const auto sharing_type = GetParam();
    if (sharing_type != RemoteTensorSharingType::PLUGIN_CL_TENSOR && !OpenCL(context).supports_usm()) {
        GTEST_SKIP() << "USM is not supported";
    }

    const auto type = ov::element::f32;
    const ov::Shape owner_shape{2, 4};
    auto owner = create_tensor(context, sharing_type, type, owner_shape);
    std::vector<float> owner_data(8, -1.0f);
    ov::Tensor owner_host(type, owner_shape, owner_data.data());
    owner.copy_from(owner_host);
    ov::RemoteTensor roi(owner, {0, 1}, {2, 3});

    std::vector<float> input{2.25f, -1.0f, 3.5f, -1.0f, 6.75f, -1.0f, 7.5f, -1.0f};
    const ov::Strides input_strides{4 * sizeof(float), 2 * sizeof(float)};
    roi.copy_from(ov::Tensor(type, {2, 2}, input.data(), input_strides));
    owner.copy_to(owner_host);
    EXPECT_EQ(owner_data, (std::vector<float>{-1.0f, 2.25f, 3.5f, -1.0f, -1.0f, 6.75f, 7.5f, -1.0f}));

    const ov::Shape output_shape{1, 2, 3};
    const ov::Strides output_strides{12 * sizeof(float), 6 * sizeof(float), 2 * sizeof(float)};
    std::vector<float> output(12, -1.0f);
    ov::Tensor host(type, output_shape, output.data(), output_strides);
    roi.copy_to(host);
    EXPECT_EQ(host.get_shape(), output_shape);
    EXPECT_EQ(output, (std::vector<float>{2.25f, -1.0f, 3.5f, -1.0f, -1.0f, -1.0f, 6.75f, -1.0f, 7.5f, -1.0f, -1.0f, -1.0f}));
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         RemoteTensorStridedCopy,
                         testing::Values(RemoteTensorSharingType::PLUGIN_CL_TENSOR,
                                         RemoteTensorSharingType::PLUGIN_USM_HOST_TENSOR,
                                         RemoteTensorSharingType::PLUGIN_USM_DEVICE_TENSOR),
                         [](const testing::TestParamInfo<RemoteTensorSharingType>& info) {
                             return testing::PrintToString(info.param);
                         });

TEST(RemoteTensor, smoke_LockableHandling) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    if (!supports_ocl_remote_context()) {
        GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
    }

    auto core = ov::Core();
    auto remote_context = core.get_default_context(ov::test::utils::DEVICE_GPU);
    auto gpu_context = remote_context.as<ov::intel_gpu::ocl::ClContext>();
    auto type = ov::element::f32;
    ov::Shape shape = {4};

    auto remote_tensor = gpu_context.create_tensor(type, shape);

    auto host_tensor_in = ov::Tensor(type, shape);
    init_tensor(host_tensor_in);
    remote_tensor.copy_from(host_tensor_in);

    auto param_node = std::make_shared<ov::op::v0::Parameter>(type, ov::PartialShape{-1});
    auto const_node = std::make_shared<ov::op::v0::Constant>(host_tensor_in);
    auto add_node = std::make_shared<ov::op::v1::Add>(param_node, const_node);
    auto shape_of_node = std::make_shared<ov::op::v3::ShapeOf>(param_node);
    auto res1 = std::make_shared<ov::op::v0::Result>(add_node);
    auto res2 = std::make_shared<ov::op::v0::Result>(shape_of_node);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{res1, res2}, ov::ParameterVector{param_node});

    auto compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU, ov::hint::inference_precision(ov::element::f32));
    auto request = compiled_model.create_infer_request();
    request.set_input_tensor(remote_tensor);

    request.infer();
    auto res = request.get_output_tensor(0);
    auto host_res = ov::Tensor(type, shape);
    res.copy_to(host_res);

    for (size_t i = 0; i < ov::shape_size(host_tensor_in.get_shape()); i++) {
        ASSERT_EQ(host_res.data<float>()[i], host_tensor_in.data<float>()[i] * 2);
    }
}

TEST_P(RemoteTensor, smoke_CopyFrom) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif

    const auto& [type, sharing_type, p] = GetParam();

    auto core = ov::Core();
    auto remote_context = core.get_default_context(ov::test::utils::DEVICE_GPU);
    auto gpu_context = remote_context.as<ov::intel_gpu::ocl::ClContext>();
    bool use_roi = p.begin != ov::Coordinate{} && p.end != ov::Coordinate{};

    auto host_tensor_ref = ov::Tensor(type, p.src_shape);
    init_tensor(host_tensor_ref);

    auto first_remote_tensor = create_tensor(gpu_context, sharing_type, type, p.src_shape);
    auto second_remote_tensor = create_tensor(gpu_context, sharing_type, type, p.dst_shape);

    // Copy from remote tensor to remote tensor
    second_remote_tensor.copy_from(first_remote_tensor);

    // Check updated shape after copy_from call
    ASSERT_EQ(second_remote_tensor.get_shape(), first_remote_tensor.get_shape());

    // Copy from host tensor to remote tensor
    if (use_roi) {
        auto roi_host_tensor_ref = ov::Tensor(host_tensor_ref, p.begin, p.end);
        auto roi_second_remote_tensor = ov::RemoteTensor(second_remote_tensor, p.begin, p.end);
        auto second_remote_tensor_shape = second_remote_tensor.get_shape();

        roi_second_remote_tensor.copy_from(roi_host_tensor_ref);

        // Ensure that the shape of the underlying RemoteTensor of RoiRemoteTensor remains unchanged
        ASSERT_EQ(second_remote_tensor.get_shape(), second_remote_tensor_shape);
        ASSERT_EQ(roi_second_remote_tensor.get_shape(), roi_host_tensor_ref.get_shape());

        auto result_host_tensor = ov::Tensor(type, roi_second_remote_tensor.get_shape());
        roi_second_remote_tensor.copy_to(result_host_tensor);

        compare_tensors(roi_host_tensor_ref, result_host_tensor);
    } else {
        second_remote_tensor.copy_from(host_tensor_ref);

        auto result_host_tensor = ov::Tensor(type, p.src_shape);
        second_remote_tensor.copy_to(result_host_tensor);

        compare_tensors(host_tensor_ref, result_host_tensor);
    }
}

TEST_P(RemoteTensor, smoke_CopyTo) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif

    const auto& [type, sharing_type, p] = GetParam();

    auto core = ov::Core();
    auto remote_context = core.get_default_context(ov::test::utils::DEVICE_GPU);
    auto gpu_context = remote_context.as<ov::intel_gpu::ocl::ClContext>();
    bool use_roi = p.begin != ov::Coordinate{} && p.end != ov::Coordinate{};

    auto host_tensor_ref = ov::Tensor(type, p.src_shape);
    init_tensor(host_tensor_ref);

    auto first_remote_tensor = create_tensor(gpu_context, sharing_type, type, p.src_shape);
    auto second_remote_tensor = create_tensor(gpu_context, sharing_type, type, p.dst_shape);

    // Copy to remote tensor from remote tensor
    first_remote_tensor.copy_to(second_remote_tensor);

    // Check updated shape after copy_to call
    ASSERT_EQ(second_remote_tensor.get_shape(), first_remote_tensor.get_shape());

    // Copy to remote tensor from host tensor
    if (use_roi) {
        auto roi_host_tensor_ref = ov::Tensor(host_tensor_ref, p.begin, p.end);
        auto roi_second_remote_tensor = ov::RemoteTensor(second_remote_tensor, p.begin, p.end);
        auto second_remote_tensor_shape = second_remote_tensor.get_shape();

        roi_host_tensor_ref.copy_to(roi_second_remote_tensor);

        // Ensure that the shape of the underlying RemoteTensor of RoiRemoteTensor remains unchanged
        ASSERT_EQ(second_remote_tensor.get_shape(), second_remote_tensor_shape);
        ASSERT_EQ(roi_second_remote_tensor.get_shape(), roi_host_tensor_ref.get_shape());

        auto result_host_tensor = ov::Tensor(type, roi_second_remote_tensor.get_shape());
        roi_second_remote_tensor.copy_to(result_host_tensor);

        compare_tensors(roi_host_tensor_ref, result_host_tensor);
    } else {
        host_tensor_ref.copy_to(second_remote_tensor);

        auto host_tensor = ov::Tensor(type, p.src_shape);
        second_remote_tensor.copy_to(host_tensor);

        compare_tensors(host_tensor_ref, host_tensor);
    }
}

INSTANTIATE_TEST_SUITE_P(copy_tests,
                         RemoteTensor,
                         ::testing::Combine(::testing::Values(ov::element::u8,
                                                              ov::element::f32),
                                            ::testing::Values(RemoteTensorSharingType::PLUGIN_CL_TENSOR,
                                                              RemoteTensorSharingType::PLUGIN_USM_DEVICE_TENSOR,
                                                              RemoteTensorSharingType::PLUGIN_HOST_TENSOR),
                                            ::testing::Values(TestParams {
                                                                  ov::Shape{4, 3, 2, 5}, ov::Shape{4, 3, 2, 5},
                                                                  ov::Coordinate{}, ov::Coordinate{}
                                                              },
                                                              TestParams {
                                                                  ov::Shape{4, 3, 2, 5}, ov::Shape{1, 3, 2, 5},
                                                                  ov::Coordinate{}, ov::Coordinate{}
                                                              },
                                                              TestParams {
                                                                  ov::Shape{4, 3, 2, 5}, ov::Shape{4, 3, 2, 5},
                                                                  ov::Coordinate{0, 0, 0, 0}, ov::Coordinate{2, 3, 2, 5}
                                                              },
                                                              TestParams {
                                                                  ov::Shape{4, 3, 2, 5}, ov::Shape{4, 3, 2, 5},
                                                                  ov::Coordinate{0, 0, 0, 4}, ov::Coordinate{2, 3, 2, 5}
                                                              },
                                                              TestParams {
                                                                  ov::Shape{4, 3, 2, 5}, ov::Shape{4, 3, 2, 5},
                                                                  ov::Coordinate{2, 1, 1, 4}, ov::Coordinate{4, 3, 2, 5}
                                                              },
                                                              TestParams {
                                                                  ov::Shape{4, 3, 2, 5}, ov::Shape{4, 3, 2, 5},
                                                                  ov::Coordinate{2, 0, 1, 0}, ov::Coordinate{4, 3, 2, 5}
                                                              },
                                                              TestParams {
                                                                  ov::Shape{4, 3, 2, 5}, ov::Shape{4, 3, 2, 5},
                                                                  ov::Coordinate{0, 1, 1, 0}, ov::Coordinate{4, 2, 2, 3}
                                                              })));

namespace {
// Sub-byte (i4) tensors can't be indexed per element, so fill/compare at byte granularity.
void fill_bytes(ov::Tensor& tensor) {
    auto* ptr = static_cast<uint8_t*>(tensor.data());
    for (size_t i = 0; i < tensor.get_byte_size(); ++i) {
        ptr[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
    }
}

// Sub-byte copy is a flat whole-byte copy, so the padded tail nibble must round-trip byte-for-byte too.
void expect_bytes_eq(const ov::Tensor& expected, const ov::Tensor& actual) {
    ASSERT_EQ(expected.get_byte_size(), actual.get_byte_size());
    const auto* e = static_cast<const uint8_t*>(expected.data());
    const auto* a = static_cast<const uint8_t*>(actual.data());
    for (size_t i = 0; i < expected.get_byte_size(); ++i) {
        ASSERT_EQ(e[i], a[i]) << "byte mismatch at offset " << i;
    }
}
}  // namespace

using RemoteTensorSubByteParams = std::tuple<ov::element::Type, RemoteTensorSharingType, ov::Shape>;

struct RemoteTensorSubByte : ::testing::TestWithParam<RemoteTensorSubByteParams> {
    void SetUp() override {
        if (!supports_ocl_remote_context()) {
            GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
        }
    }
    static std::string getTestCaseName(const testing::TestParamInfo<RemoteTensorSubByteParams>& obj) {
        const auto& [type, sharing_type, shape] = obj.param;
        std::ostringstream result;
        result << "type=" << type.get_type_name() << "_sharing=" << sharing_type << "_shape=";
        for (size_t i = 0; i < shape.size(); ++i) {
            result << (i ? "x" : "") << shape[i];
        }
        return result.str();
    }
};

TEST_P(RemoteTensorSubByte, smoke_CopyFrom) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    const auto& [type, sharing_type, shape] = GetParam();

    auto core = ov::Core();
    auto remote_context = core.get_default_context(ov::test::utils::DEVICE_GPU);
    auto gpu_context = remote_context.as<ov::intel_gpu::ocl::ClContext>();

    auto host_ref = ov::Tensor(type, shape);
    fill_bytes(host_ref);

    // host -> remote, then read back remote -> host
    auto remote_dst = create_tensor(gpu_context, sharing_type, type, shape);
    remote_dst.copy_from(host_ref);
    ASSERT_EQ(remote_dst.get_shape(), shape);

    auto host_out = ov::Tensor(type, shape);
    remote_dst.copy_to(host_out);
    expect_bytes_eq(host_ref, host_out);

    // remote -> remote
    auto remote_src = create_tensor(gpu_context, sharing_type, type, shape);
    remote_src.copy_from(host_ref);

    auto remote_dst2 = create_tensor(gpu_context, sharing_type, type, shape);
    remote_dst2.copy_from(remote_src);
    ASSERT_EQ(remote_dst2.get_shape(), shape);

    auto host_out2 = ov::Tensor(type, shape);
    remote_dst2.copy_to(host_out2);
    expect_bytes_eq(host_ref, host_out2);
}

TEST_P(RemoteTensorSubByte, smoke_CopyTo) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    const auto& [type, sharing_type, shape] = GetParam();

    auto core = ov::Core();
    auto remote_context = core.get_default_context(ov::test::utils::DEVICE_GPU);
    auto gpu_context = remote_context.as<ov::intel_gpu::ocl::ClContext>();

    auto host_ref = ov::Tensor(type, shape);
    fill_bytes(host_ref);

    // remote -> remote via copy_to
    auto remote_src = create_tensor(gpu_context, sharing_type, type, shape);
    remote_src.copy_from(host_ref);

    auto remote_dst = create_tensor(gpu_context, sharing_type, type, shape);
    remote_src.copy_to(remote_dst);
    ASSERT_EQ(remote_dst.get_shape(), shape);

    auto host_out = ov::Tensor(type, shape);
    remote_dst.copy_to(host_out);
    expect_bytes_eq(host_ref, host_out);

    // host -> remote via host.copy_to(remote)
    auto remote_dst2 = create_tensor(gpu_context, sharing_type, type, shape);
    host_ref.copy_to(remote_dst2);

    auto host_out2 = ov::Tensor(type, shape);
    remote_dst2.copy_to(host_out2);
    expect_bytes_eq(host_ref, host_out2);
}

INSTANTIATE_TEST_SUITE_P(smoke_copy_sub_byte,
                         RemoteTensorSubByte,
                         ::testing::Combine(::testing::Values(ov::element::i4, ov::element::u2),
                                            ::testing::Values(RemoteTensorSharingType::PLUGIN_CL_TENSOR,
                                                              RemoteTensorSharingType::PLUGIN_USM_DEVICE_TENSOR,
                                                              RemoteTensorSharingType::PLUGIN_HOST_TENSOR),
                                            ::testing::Values(ov::Shape{4, 16},
                                                              ov::Shape{3, 5})),
                         RemoteTensorSubByte::getTestCaseName);

TEST(RemoteTensor, smoke_CanSetRoiRemoteTensor) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    if (!supports_ocl_remote_context()) {
        GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
    }
    auto core = ov::Core();
    auto model = ov::test::behavior::getDefaultNGraphFunctionForTheDevice();

    auto compiled_model = core.compile_model(model, ov::test::utils::DEVICE_GPU);

    auto input = model->get_parameters().at(0);
    auto output = model->get_results().at(0);

    auto input_shape = input->get_shape();
    auto output_shape = output->get_shape();

    auto gpu_context = compiled_model.get_context().as<ov::intel_gpu::ocl::ClContext>();
    cl_context ctx = gpu_context;
    auto ocl_instance = std::make_shared<OpenCL>(ctx);

    auto host_tensor = ov::Tensor(input->get_element_type(), input_shape);
    init_tensor(host_tensor);

    auto output_tensor_copy_0 = ov::Tensor(output->get_element_type(), output_shape);
    auto output_tensor_copy_1 = ov::Tensor(output->get_element_type(), output_shape);

    auto infer_request = compiled_model.create_infer_request();
    {
        auto user_input_tensor = gpu_context.create_tensor(input->get_element_type(), input_shape);
        auto user_output_tensor = gpu_context.create_tensor(output->get_element_type(), output_shape);

        user_input_tensor.copy_from(host_tensor);

        infer_request.set_tensor(input, user_input_tensor);
        infer_request.set_tensor(output, user_output_tensor);

        OV_ASSERT_NO_THROW(infer_request.infer());

        auto output_tensor = infer_request.get_tensor(output);
        ASSERT_EQ(output_tensor.get_shape(), output_shape);

        output_tensor.copy_to(output_tensor_copy_0);
    }
    {
        auto larger_input_shape = input_shape;
        for (size_t i = 0; i < input_shape.size(); i++)
            larger_input_shape[i] += 2;

        auto larger_output_shape = input_shape;
        for (size_t i = 0; i < input_shape.size(); i++)
            larger_output_shape[i] += 2;

        auto roi_begin = ov::Coordinate(input_shape.size(), 2);
        auto roi_end = ov::Coordinate(larger_input_shape);

        auto user_input_tensor = gpu_context.create_tensor(input->get_element_type(), larger_input_shape);
        auto user_input_tensor_roi = ov::RemoteTensor(user_input_tensor, roi_begin, roi_end);
        auto user_output_tensor = gpu_context.create_tensor(output->get_element_type(), larger_output_shape);
        auto user_output_tensor_roi = ov::RemoteTensor(user_output_tensor, roi_begin, roi_end);

        user_input_tensor_roi.copy_from(host_tensor);

        infer_request.set_tensor(input, user_input_tensor_roi);
        infer_request.set_tensor(output, user_output_tensor_roi);

        OV_ASSERT_NO_THROW(infer_request.infer());

        auto output_tensor = infer_request.get_tensor(output);
        ASSERT_EQ(output_tensor.get_shape(), output_shape);

        output_tensor.copy_to(output_tensor_copy_1);
    }

    compare_tensors(output_tensor_copy_0, output_tensor_copy_1);
}


using RemoteTensorDataTypesOptionsParams = std::tuple<ov::element::Type_t>;
class OVRemoteTensorDataType_Test : public OVRemoteTensor_Test,
        public testing::WithParamInterface<RemoteTensorDataTypesOptionsParams> {
protected:
    std::shared_ptr<ov::Model> fn_ptr;
    std::string deviceName;
    ov::AnyMap config;
    ov::element::Type_t element_type;

public:
    void SetUp() override {
        if (!supports_ocl_remote_context()) {
            GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
        }
        deviceName = ov::test::utils::DEVICE_GPU;
        std::tie(element_type) = this->GetParam();
        config = {ov::hint::inference_precision(ov::element::f16),
                ov::hint::model_priority(ov::hint::Priority::HIGH),
                ov::hint::execution_mode(ov::hint::ExecutionMode::PERFORMANCE),
                ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY)};

        auto input1 = std::make_shared<ov::op::v0::Parameter>(element_type, ov::Shape{1, 2, 10, 10});
        auto constant = ov::op::v0::Constant::create(element_type, ov::Shape{1, 2, 10, 10}, {1});
        auto add = std::make_shared<ov::op::v1::Add>(input1, constant);
        fn_ptr = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{input1});
    }
    static std::string getTestCaseName(const testing::TestParamInfo<RemoteTensorDataTypesOptionsParams>& obj) {
        const auto& [elem_type] = obj.param;

        std::ostringstream result;
        result << "OVRemoteTensorTest_" << elem_type;
        return result.str();
    }
};

TEST_P(OVRemoteTensorDataType_Test, smoke_RemoteTensorDataType) {
#if defined(ANDROID)
    GTEST_SKIP();
#endif
    auto ppp = ov::preprocess::PrePostProcessor(fn_ptr);
    ppp.output(0).tensor().set_element_type(element_type);
    auto ov_model = ppp.build();

    auto core = ov::Core();
    ov::CompiledModel compiled_model = core.compile_model(ov_model, deviceName, config);

    // regular inference
    auto inf_req = compiled_model.create_infer_request();
    auto input_element_type = inf_req.get_input_tensor(0).get_element_type();
    auto input_shape = inf_req.get_input_tensor(0).get_shape();
    auto output_element_type = inf_req.get_output_tensor(0).get_element_type();
    auto output_shape = inf_req.get_output_tensor(0).get_shape();

    ASSERT_EQ(input_element_type, element_type);
    ASSERT_EQ(output_element_type, element_type);

    auto remote_context = compiled_model.get_context().as<ov::intel_gpu::ocl::ClContext>();
    auto input_tensor = ov::test::utils::create_and_fill_tensor(input_element_type, input_shape);
    auto output_tensor = ov::test::utils::create_and_fill_tensor(output_element_type, output_shape);

    auto input_cl_tensor = remote_context.create_tensor(input_element_type, input_shape);
    auto output_cl_tensor =  remote_context.create_tensor(output_element_type, output_shape);

    input_cl_tensor.copy_from(input_tensor);

    inf_req.set_input_tensor(0, input_tensor);
    inf_req.set_output_tensor(0, output_tensor);
    inf_req.infer();

    inf_req.set_input_tensor(0, input_cl_tensor);
    inf_req.set_output_tensor(0, output_cl_tensor);
    inf_req.infer();

    auto tmp_tensor = ov::Tensor(output_element_type, output_shape);
    output_cl_tensor.copy_to(tmp_tensor);

    if (element_type == ov::element::i16) {
        compare_data<ov::element_type_traits<ov::element::i16>::value_type>(output_tensor, tmp_tensor);
    } else if (element_type == ov::element::u16) {
        compare_data<ov::element_type_traits<ov::element::u16>::value_type>(output_tensor, tmp_tensor);
    } else if (element_type == ov::element::u32) {
        compare_data<ov::element_type_traits<ov::element::u32>::value_type>(output_tensor, tmp_tensor);
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_RemoteTensorDataType, OVRemoteTensorDataType_Test,
                         ::testing::Combine(::testing::Values(ov::element::Type_t::i16,
                                                              ov::element::Type_t::u16,
                                                              ov::element::Type_t::u32)),
                         OVRemoteTensorDataType_Test::getTestCaseName);

TEST(GpuRemoteTensorFromCpu, smoke_allocAlignedCPUMemory) {
    if (!supports_ocl_remote_context()) {
        GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
    }
    ov::Core core;
    std::string target_device = ov::test::utils::DEVICE_GPU;
    uint32_t cacheline_size = core.get_property(target_device, ov::intel_gpu::cacheline_size);
    ASSERT_GT(cacheline_size, 0u);
    const size_t float_size = sizeof(float);
    const ov::Shape shape{cacheline_size/float_size};
    const size_t element_count = ov::shape_size(shape);
    const size_t byte_size = element_count * sizeof(float);
    auto ctx = core.get_default_context(target_device).as<ov::intel_gpu::ocl::ClContext>();
    void* input_ptr = ov::util::aligned_alloc(byte_size, cacheline_size);
    void* output_ptr = ov::util::aligned_alloc(byte_size, cacheline_size);

    std::fill_n(static_cast<float*>(input_ptr), element_count, 2.0f);
    std::fill_n(static_cast<float*>(output_ptr), element_count, 0.0f);

    {
        auto remote_input_tensor = ctx.create_tensor(
            ov::element::f32,
            shape,
            ov::intel_gpu::VirtualAddressMemory(input_ptr, -1, ov::intel_gpu::AccessMode::READ));
        auto remote_output_tensor = ctx.create_tensor(ov::element::f32,
                                                      shape,
                                                      ov::intel_gpu::VirtualAddressMemory(output_ptr));

        auto model = make_copy_model(shape);
        auto compiled = core.compile_model(model, ctx);
        auto infer_req = compiled.create_infer_request();
        infer_req.set_tensor(compiled.input(), remote_input_tensor);
        infer_req.set_tensor(compiled.output(), remote_output_tensor);
        infer_req.infer();

        for (size_t i = 0; i < element_count; ++i) {
            EXPECT_FLOAT_EQ(static_cast<float*>(output_ptr)[i], 2.0f) << "Mismatch at index " << i;
        }
    }

    ov::util::aligned_free(input_ptr);
    ov::util::aligned_free(output_ptr);
}

TEST(GpuRemoteTensorFromCpu, smoke_reuseImportOfSameCPUMemory) {
    if (!supports_ocl_remote_context()) {
        GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
    }
    ov::Core core;
    std::string target_device = ov::test::utils::DEVICE_GPU;
    uint32_t cacheline_size = core.get_property(target_device, ov::intel_gpu::cacheline_size);
    ASSERT_GT(cacheline_size, 0u);
    const ov::Shape shape{cacheline_size / sizeof(float)};
    const size_t byte_size = ov::shape_size(shape) * sizeof(float);
    auto ctx = core.get_default_context(target_device).as<ov::intel_gpu::ocl::ClContext>();
    void* input_ptr = ov::util::aligned_alloc(byte_size, cacheline_size);

    {
        auto first_tensor =
            ctx.create_tensor(ov::element::f32,
                              shape,
                              ov::intel_gpu::VirtualAddressMemory(input_ptr, static_cast<int64_t>(byte_size)));
        auto second_tensor =
            ctx.create_tensor(ov::element::f32,
                              shape,
                              ov::intel_gpu::VirtualAddressMemory(input_ptr, static_cast<int64_t>(byte_size)));

        // Both tensors are alive, so the second import is expected to be served from the context memory cache.
        EXPECT_EQ(first_tensor.get(), second_tensor.get());
    }

    ov::util::aligned_free(input_ptr);
}

#if !defined(_WIN32)
// Regression test for a cached host pointer import which outlived every tensor that wrapped it: once the
// application maps another file over the same virtual address range, the cache key repeats
// (pointer, size, access mode, shape and element type are all unchanged), so a context lifetime entry
// would hand out the buffer imported for the previous file instead of importing the new one.
class GpuRemoteTensorFromRecycledMapping : public ::testing::Test {
protected:
    // Page aligned pointer and a size which is a multiple of any device cacheline size, as host pointer import requires
    static constexpr size_t buffer_size = 64 * 1024;

    std::filesystem::path m_first_file;
    std::filesystem::path m_second_file;
    void* m_mapping = nullptr;
    void* m_output_ptr = nullptr;

    void SetUp() override {
        const auto prefix = ov::test::utils::generateTestFilePrefix();
        m_first_file = prefix + "_first.bin";
        m_second_file = prefix + "_second.bin";
    }

    void TearDown() override {
        if (m_mapping != nullptr)
            munmap(m_mapping, buffer_size);
        if (m_output_ptr != nullptr)
            ov::util::aligned_free(m_output_ptr);
        std::error_code ec;
        std::filesystem::remove(m_first_file, ec);
        std::filesystem::remove(m_second_file, ec);
    }

    static void write_file(const std::filesystem::path& path, const std::vector<float>& values) {
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
    }

    // MAP_FIXED replaces the previously mapped file at the very same address atomically, so the pointer the import
    // is keyed on is guaranteed to be reused and there is no unmapped gap in between.
    void map_over_reservation(const std::filesystem::path& path) {
        const int fd = open(path.c_str(), O_RDWR);
        ASSERT_NE(fd, -1);
        void* ptr = mmap(m_mapping, buffer_size, PROT_READ | PROT_WRITE, MAP_FIXED | MAP_PRIVATE, fd, 0);
        close(fd);
        ASSERT_NE(ptr, MAP_FAILED);
        ASSERT_EQ(ptr, m_mapping);
    }
};

TEST_F(GpuRemoteTensorFromRecycledMapping, smoke_remappedFileIsNotServedFromCache) {
    if (!supports_ocl_remote_context()) {
        GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
    }
    ov::Core core;
    std::string target_device = ov::test::utils::DEVICE_GPU;
    const ov::Shape shape{buffer_size / sizeof(float)};
    const size_t element_count = ov::shape_size(shape);

    std::vector<float> first_values(element_count);
    std::vector<float> second_values(element_count);
    for (size_t i = 0; i < element_count; ++i) {
        first_values[i] = static_cast<float>(i + 1);
        second_values[i] = -static_cast<float>(i + 1);
    }
    write_file(m_first_file, first_values);
    write_file(m_second_file, second_values);

    // Reserve the range once, so both files can be mapped at exactly the same address
    m_mapping = mmap(nullptr, buffer_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(m_mapping, MAP_FAILED);

    uint32_t cacheline_size = core.get_property(target_device, ov::intel_gpu::cacheline_size);
    ASSERT_GT(cacheline_size, 0u);
    ASSERT_EQ(buffer_size % cacheline_size, 0u);
    auto ctx = core.get_default_context(target_device).as<ov::intel_gpu::ocl::ClContext>();
    m_output_ptr = ov::util::aligned_alloc(buffer_size, cacheline_size);

    // The mapping is imported with CL_MEM_USE_HOST_PTR, so a host side read may return the content of the currently
    // mapped file even when the device still sees the pages of the previously mapped one.
    auto copy_mapping_on_device = [&]() {
        std::fill_n(static_cast<float*>(m_output_ptr), element_count, 0.0f);
        auto input_tensor = ctx.create_tensor(
            ov::element::f32,
            shape,
            ov::intel_gpu::VirtualAddressMemory(m_mapping,
                                                static_cast<int64_t>(buffer_size),
                                                ov::intel_gpu::AccessMode::READ));
        auto output_tensor =
            ctx.create_tensor(ov::element::f32,
                              shape,
                              ov::intel_gpu::VirtualAddressMemory(m_output_ptr, static_cast<int64_t>(buffer_size)));

        auto model = make_copy_model(shape);
        auto compiled = core.compile_model(model, ctx);
        auto infer_req = compiled.create_infer_request();
        infer_req.set_tensor(compiled.input(), input_tensor);
        infer_req.set_tensor(compiled.output(), output_tensor);
        infer_req.infer();

        const auto* output_values = static_cast<const float*>(m_output_ptr);
        return std::vector<float>(output_values, output_values + element_count);
    };

    ASSERT_NO_FATAL_FAILURE(map_over_reservation(m_first_file));
    const auto first_result = copy_mapping_on_device();
    for (size_t i = 0; i < element_count; ++i) {
        ASSERT_FLOAT_EQ(first_result[i], first_values[i]) << "Mismatch at index " << i;
    }

    ASSERT_NO_FATAL_FAILURE(map_over_reservation(m_second_file));
    const auto second_result = copy_mapping_on_device();
    for (size_t i = 0; i < element_count; ++i) {
        ASSERT_FLOAT_EQ(second_result[i], second_values[i]) << "Mismatch at index " << i;
    }

    // Finally drop the mapping the entries were keyed on while keeping the address reserved and inaccessible.
    ASSERT_NE(mmap(m_mapping, buffer_size, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0), MAP_FAILED);
    ASSERT_THROW(ctx.create_tensor(ov::element::f32,
                                   shape,
                                   ov::intel_gpu::VirtualAddressMemory(m_mapping,
                                                                       static_cast<int64_t>(buffer_size),
                                                                       ov::intel_gpu::AccessMode::READ)),
                 ov::Exception);
}


#endif  // !defined(_WIN32)


using MmapFileMemoryParams = std::tuple<std::size_t, std::size_t>;

class GpuRemoteTensorFromFile : public ::testing::TestWithParam<MmapFileMemoryParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<MmapFileMemoryParams>& obj) {
        const auto& [offset, bytes_after_offset] = obj.param;
        return "offset_" + std::to_string(offset) + "_bytes_after_offset_" + std::to_string(bytes_after_offset);
    }

protected:
    std::filesystem::path m_file_path;

    void SetUp() override {
        if (!supports_ocl_remote_context()) {
            GTEST_SKIP() << "OpenCL remote context requires OCL runtime or ZE with LEO support";
        }
        m_file_path = ov::test::utils::generateTestFilePrefix() + ".bin";
    }

    void TearDown() override {
        std::error_code ec;
        std::filesystem::remove(m_file_path, ec);
    }

    static void write_data_at_offset(const std::filesystem::path& path,
                                     std::size_t offset,
                                     const std::vector<float>& values) {
        std::ofstream file(path, std::ios::binary);
        if (offset > 0) {
            const std::vector<char> padding(offset, 0);
            file.write(padding.data(), padding.size());
        }
        file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
    }

    static std::vector<float> make_values(std::size_t element_count) {
        std::vector<float> values(element_count);
        for (std::size_t i = 0; i < element_count; ++i) {
            values[i] = static_cast<float>(i + 1);
        }
        return values;
    }
};

TEST_P(GpuRemoteTensorFromFile, smoke_mmapFileMemoryAsInput) {
    const auto& [offset, bytes_after_offset] = GetParam();

    ov::Core core;
    std::string target_device = ov::test::utils::DEVICE_GPU;
    const ov::Shape shape{bytes_after_offset / sizeof(float)};
    const size_t element_count = ov::shape_size(shape);
    auto ctx = core.get_default_context(target_device).as<ov::intel_gpu::ocl::ClContext>();

    const auto input_values = make_values(element_count);
    write_data_at_offset(m_file_path, offset, input_values);
    ASSERT_EQ(std::filesystem::file_size(m_file_path), offset + bytes_after_offset);

    const std::size_t cacheline = core.get_property(target_device, ov::intel_gpu::cacheline_size);
    const std::size_t output_buffer_size = ((bytes_after_offset + cacheline - 1) / cacheline) * cacheline;
    void* output_ptr = ov::util::aligned_alloc(output_buffer_size, cacheline);
    std::fill_n(static_cast<char*>(output_ptr), output_buffer_size, 0);

    {
        auto remote_input_tensor =
            ctx.create_tensor(ov::element::f32, shape, ov::intel_gpu::FileDescriptor{m_file_path, offset});
        ASSERT_TRUE(remote_input_tensor.is<ov::intel_gpu::ocl::ClBufferTensor>());
        auto remote_output_tensor =
            ctx.create_tensor(ov::element::f32,
                              shape,
                              ov::intel_gpu::VirtualAddressMemory(output_ptr, static_cast<int64_t>(output_buffer_size)));

        auto model = make_copy_model(shape);
        auto compiled = core.compile_model(model, ctx);
        auto infer_req = compiled.create_infer_request();
        infer_req.set_tensor(compiled.input(), remote_input_tensor);
        infer_req.set_tensor(compiled.output(), remote_output_tensor);
        infer_req.infer();

        for (size_t i = 0; i < element_count; ++i) {
            EXPECT_FLOAT_EQ(static_cast<float*>(output_ptr)[i], input_values[i]) << "Mismatch at index " << i;
        }
    }

    ov::util::aligned_free(output_ptr);
}

TEST_P(GpuRemoteTensorFromFile, smoke_mmapFileMemoryAsOutput) {
    const auto& [offset, bytes_after_offset] = GetParam();

    ov::Core core;
    std::string target_device = ov::test::utils::DEVICE_GPU;
    const ov::Shape shape{bytes_after_offset / sizeof(float)};
    const size_t element_count = ov::shape_size(shape);
    auto ctx = core.get_default_context(target_device).as<ov::intel_gpu::ocl::ClContext>();

    const auto input_values = make_values(element_count);
    write_data_at_offset(m_file_path, offset, std::vector<float>(element_count, 0.0f));
    ASSERT_EQ(std::filesystem::file_size(m_file_path), offset + bytes_after_offset);

    {
        auto remote_output_tensor = ctx.create_tensor(
            ov::element::f32,
            shape,
            ov::intel_gpu::FileDescriptor{m_file_path, offset, ov::intel_gpu::AccessMode::READ_WRITE});

        auto model = make_copy_model(shape);
        auto compiled = core.compile_model(model, ctx);
        auto infer_req = compiled.create_infer_request();
        infer_req.set_tensor(compiled.input(),
                             ov::Tensor(ov::element::f32, shape, const_cast<float*>(input_values.data())));
        infer_req.set_tensor(compiled.output(), remote_output_tensor);
        infer_req.infer();
    }

    std::vector<float> file_content(element_count, 0.0f);
    std::ifstream file(m_file_path, std::ios::binary);
    file.seekg(offset);
    file.read(reinterpret_cast<char*>(file_content.data()), bytes_after_offset);
    for (size_t i = 0; i < element_count; ++i) {
        EXPECT_FLOAT_EQ(file_content[i], input_values[i]) << "Mismatch in file at index " << i;
    }
}

static std::vector<MmapFileMemoryParams> generate_mmap_file_memory_params() {
#ifdef _WIN32
    // Windows maps file views with 64K allocation granularity
    const std::size_t mmap_granularity = 65536;
#else
    // Page size varies per platform: 4K on x86-64, 16K or 64K on some ARM64 Linux distributions.
    const auto mmap_granularity = static_cast<std::size_t>(ov::util::get_system_page_size());
#endif
    const std::vector<std::pair<std::size_t, std::size_t>> layouts{
        // Sizes smaller than / not divisible by the device cacheline size, e.g. f32 with shape {1}.
        {0, sizeof(float)},
        {mmap_granularity, 3 * sizeof(float)},
        {0, 256},
        {0, 4 * mmap_granularity},
        {mmap_granularity, 256},
        {2 * mmap_granularity, 256},
        {16 * mmap_granularity, 256},
        {mmap_granularity, mmap_granularity},
        {3 * mmap_granularity, 4 * mmap_granularity},
        {8 * mmap_granularity, 16 * mmap_granularity}};

    std::vector<MmapFileMemoryParams> params;
    params.reserve(layouts.size());
    for (const auto& [offset, bytes_after_offset] : layouts) {
        params.emplace_back(offset, bytes_after_offset);
    }
    return params;
}

INSTANTIATE_TEST_SUITE_P(smoke_mmapFileMemory,
                         GpuRemoteTensorFromFile,
                         ::testing::ValuesIn(generate_mmap_file_memory_params()),
                         GpuRemoteTensorFromFile::getTestCaseName);
