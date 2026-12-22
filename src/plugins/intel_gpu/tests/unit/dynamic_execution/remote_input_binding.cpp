// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <vector>

#include "openvino/op/add.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/intel_gpu/ocl/ocl.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "test_utils.h"

// A remote input bound by the previous inference of a request is not prepared again. These cases must still read the tensor
// the request is given: new contents of the same tensor, a tensor replaced by set_tensor, and two requests that share one
// network and bind different tensors. A tensor of another shape is checked before it is used on a static port, and bound
// again on a dynamic port, also when set_shape() kept its buffer.
namespace {

const ov::Shape shape{1, 16};

class remote_input_binding : public ::testing::Test {
protected:
    void SetUp() override {
#ifdef OV_GPU_WITH_SYCL_RT
        GTEST_SKIP() << "RemoteTensor is not supported with SYCL runtime yet";
#endif
        compile(shape);
    }

    void compile(const ov::PartialShape& port_shape) {
        auto a = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, port_shape);
        auto b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, port_shape);
        auto add = std::make_shared<ov::op::v1::Add>(a, b);
        model = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{a, b});
        context = core.get_default_context("GPU");
        compiled_model = core.compile_model(model, context, ov::hint::inference_precision(ov::element::f32), ov::num_streams(1));
    }

    ov::RemoteTensor make_input(float value, const ov::Shape& tensor_shape = shape) {
        auto tensor = context.create_tensor(ov::element::f32, tensor_shape);
        fill(tensor, value);
        return tensor;
    }

    static void fill(ov::RemoteTensor& tensor, float value) {
        ov::Tensor host(ov::element::f32, tensor.get_shape());
        std::fill_n(host.data<float>(), host.get_size(), value);
        tensor.copy_from(host);
    }

    static void infer_and_check(ov::InferRequest& request, float expected, const ov::Shape& expected_shape = shape) {
        request.infer();
        auto output = request.get_output_tensor(0);
        ASSERT_EQ(output.get_shape(), expected_shape);
        const auto* data = output.data<const float>();
        for (size_t i = 0; i < output.get_size(); ++i) {
            ASSERT_FLOAT_EQ(data[i], expected) << "index " << i;
        }
    }

    ov::Core core;
    std::shared_ptr<ov::Model> model;
    ov::RemoteContext context;
    ov::CompiledModel compiled_model;
};

TEST_F(remote_input_binding, same_tensor_new_contents) {
    auto request = compiled_model.create_infer_request();
    auto a = make_input(1.0f);
    request.set_input_tensor(0, a);
    request.set_input_tensor(1, make_input(10.0f));
    infer_and_check(request, 11.0f);
    infer_and_check(request, 11.0f);
    fill(a, 2.0f);
    infer_and_check(request, 12.0f);
}

TEST_F(remote_input_binding, tensor_replaced_by_set_tensor) {
    auto request = compiled_model.create_infer_request();
    request.set_input_tensor(0, make_input(1.0f));
    request.set_input_tensor(1, make_input(10.0f));
    infer_and_check(request, 11.0f);
    infer_and_check(request, 11.0f);
    request.set_input_tensor(0, make_input(3.0f));
    infer_and_check(request, 13.0f);
    std::vector<float> host(ov::shape_size(shape), 4.0f);
    request.set_input_tensor(0, ov::Tensor(ov::element::f32, shape, host.data()));
    infer_and_check(request, 14.0f);
}

// set_shape() to a larger shape reallocates the tensor, so the same tensor is backed by a new buffer.
TEST_F(remote_input_binding, same_tensor_reallocated) {
    auto request = compiled_model.create_infer_request();
    auto a = make_input(1.0f);
    request.set_input_tensor(0, a);
    request.set_input_tensor(1, make_input(10.0f));
    infer_and_check(request, 11.0f);
    a.set_shape({1, 64});
    a.set_shape(shape);
    fill(a, 5.0f);
    infer_and_check(request, 15.0f);
}

TEST_F(remote_input_binding, requests_sharing_network) {
    auto first = compiled_model.create_infer_request();
    auto second = compiled_model.create_infer_request();
    auto b = make_input(10.0f);
    first.set_input_tensor(0, make_input(1.0f));
    first.set_input_tensor(1, b);
    second.set_input_tensor(0, make_input(2.0f));
    second.set_input_tensor(1, b);
    for (int i = 0; i < 3; ++i) {
        SCOPED_TRACE("round " + std::to_string(i));
        infer_and_check(first, 11.0f);
        infer_and_check(second, 12.0f);
    }
}

// A request does not keep a buffer its tensor gave up: the tensor is reallocated after the shared network bound the other
// request's tensor, so the old buffer must be released as for a tensor no request has seen.
TEST_F(remote_input_binding, reallocated_buffer_released) {
    auto first = compiled_model.create_infer_request();
    auto second = compiled_model.create_infer_request();
    auto a = make_input(1.0f);
    auto b = make_input(10.0f);
    first.set_input_tensor(0, a);
    first.set_input_tensor(1, b);
    second.set_input_tensor(0, make_input(2.0f));
    second.set_input_tensor(1, b);
    infer_and_check(first, 11.0f);
    infer_and_check(second, 12.0f);
    const auto used_bytes = [&] {
        uint64_t total = 0;
        for (const auto& stat : core.get_property("GPU", ov::intel_gpu::memory_statistics)) {
            total += stat.second;
        }
        return total;
    };
    auto unbound = make_input(0.0f);
    const auto before_unbound = used_bytes();
    unbound.set_shape({1, 64});
    const auto unbound_delta = used_bytes() - before_unbound;
    const auto before = used_bytes();
    a.set_shape({1, 64});
    EXPECT_EQ(used_bytes() - before, unbound_delta);
}

// With the application's queue, start_async() enqueues the inference before the core checks the tensors. A smaller shape
// keeps the buffer, and the inference must not run on the previous view of the tensor.
TEST_F(remote_input_binding, smaller_shape_with_user_queue) {
    if (!context.is<ov::intel_gpu::ocl::ClContext>()) {
        GTEST_SKIP() << "No OpenCL interoperability";
    }
    auto gpu_context = context.as<ov::intel_gpu::ocl::ClContext>();
    cl::Context cl_context(gpu_context.get(), true);
    cl::CommandQueue queue(cl_context, cl_context.getInfo<CL_CONTEXT_DEVICES>()[0]);
    ov::RemoteContext user_context = ov::intel_gpu::ocl::ClContext(core, queue.get());
    auto request = core.compile_model(model, user_context, ov::hint::inference_precision(ov::element::f32)).create_infer_request();
    auto a = user_context.create_tensor(ov::element::f32, shape);
    auto b = user_context.create_tensor(ov::element::f32, shape);
    auto out = user_context.create_tensor(ov::element::f32, shape);
    fill(a, 1.0f);
    fill(b, 10.0f);
    request.set_input_tensor(0, a);
    request.set_input_tensor(1, b);
    request.set_output_tensor(0, out);
    request.start_async();
    request.wait();
    fill(out, -1.0f);
    a.set_shape({1, 8});
    EXPECT_ANY_THROW(request.start_async());
    queue.finish();
    ov::Tensor host(ov::element::f32, shape);
    out.copy_to(host);
    for (size_t i = 0; i < host.get_size(); ++i) {
        ASSERT_FLOAT_EQ(host.data<const float>()[i], -1.0f) << "index " << i;
    }
}

class remote_input_binding_dynamic : public remote_input_binding {
protected:
    void SetUp() override {
#ifdef OV_GPU_WITH_SYCL_RT
        GTEST_SKIP() << "RemoteTensor is not supported with SYCL runtime yet";
#endif
        compile(ov::PartialShape{1, -1});
    }
};

TEST_F(remote_input_binding_dynamic, same_tensor_new_contents) {
    auto request = compiled_model.create_infer_request();
    auto a = make_input(1.0f);
    request.set_input_tensor(0, a);
    request.set_input_tensor(1, make_input(10.0f));
    infer_and_check(request, 11.0f);
    infer_and_check(request, 11.0f);
    fill(a, 2.0f);
    infer_and_check(request, 12.0f);
}

// A smaller set_shape() keeps the buffer, so only the shape shows that the network still holds the previous view.
TEST_F(remote_input_binding_dynamic, same_tensor_smaller_shape) {
    auto request = compiled_model.create_infer_request();
    auto a = make_input(1.0f);
    auto b = make_input(10.0f);
    request.set_input_tensor(0, a);
    request.set_input_tensor(1, b);
    infer_and_check(request, 11.0f);
    const ov::Shape smaller{1, 8};
    a.set_shape(smaller);
    b.set_shape(smaller);
    fill(a, 2.0f);
    fill(b, 20.0f);
    infer_and_check(request, 22.0f, smaller);
    infer_and_check(request, 22.0f, smaller);
    a.set_shape(shape);
    b.set_shape(shape);
    fill(a, 3.0f);
    fill(b, 30.0f);
    infer_and_check(request, 33.0f);
}

// A larger set_shape() reallocates the tensor; set back to the shape it was bound with, it is backed by another new buffer.
TEST_F(remote_input_binding_dynamic, same_tensor_reallocated) {
    auto request = compiled_model.create_infer_request();
    auto a = make_input(1.0f);
    auto b = make_input(10.0f);
    request.set_input_tensor(0, a);
    request.set_input_tensor(1, b);
    infer_and_check(request, 11.0f);
    const ov::Shape larger{1, 64};
    a.set_shape(larger);
    b.set_shape(larger);
    fill(a, 2.0f);
    fill(b, 20.0f);
    infer_and_check(request, 22.0f, larger);
    a.set_shape({1, 128});
    a.set_shape(larger);
    fill(a, 3.0f);
    infer_and_check(request, 23.0f, larger);
}

TEST_F(remote_input_binding_dynamic, requests_sharing_network) {
    auto first = compiled_model.create_infer_request();
    auto second = compiled_model.create_infer_request();
    const ov::Shape smaller{1, 8};
    first.set_input_tensor(0, make_input(1.0f));
    first.set_input_tensor(1, make_input(10.0f));
    second.set_input_tensor(0, make_input(2.0f, smaller));
    second.set_input_tensor(1, make_input(20.0f, smaller));
    for (int i = 0; i < 3; ++i) {
        SCOPED_TRACE("round " + std::to_string(i));
        infer_and_check(first, 11.0f);
        infer_and_check(second, 22.0f, smaller);
    }
}

}  // namespace
