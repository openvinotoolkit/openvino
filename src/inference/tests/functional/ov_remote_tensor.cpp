// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gmock/gmock.h>

#include <openvino/runtime/iremote_tensor.hpp>
#include <openvino/runtime/make_tensor.hpp>
#include <openvino/runtime/remote_tensor.hpp>

using namespace ::testing;
using namespace std;

namespace {
class MockRemoteTensor : public ov::IRemoteTensor {
    std::shared_ptr<ov::ITensor> m_tensor;

public:
    using ov::IRemoteTensor::copy_from;
    using ov::IRemoteTensor::copy_to;

    MockRemoteTensor(ov::element::Type type, ov::Shape shape) : m_tensor(ov::make_tensor(type, shape)) {}
    const ov::element::Type& get_element_type() const override {
        return m_tensor->get_element_type();
    }
    const ov::Shape& get_shape() const override {
        return m_tensor->get_shape();
    }
    const ov::Strides& get_strides() const override {
        return m_tensor->get_strides();
    }
    void set_shape(ov::Shape shape) override {
        m_tensor->set_shape(std::move(shape));
    }
    MOCK_METHOD(const ov::AnyMap&, get_properties, (), (const, override));
    MOCK_METHOD(const std::string&, get_device_name, (), (const, override));
    MOCK_METHOD(void,
                copy_to,
                (const std::shared_ptr<ov::ITensor>&, size_t, size_t, const ov::Shape&),
                (const, override));
    MOCK_METHOD(void,
                copy_from,
                (const std::shared_ptr<const ov::ITensor>&, size_t, size_t, const ov::Shape&),
                (override));
};
}  // namespace

TEST(RemoteTensorOVTests, throwsOnGetParams) {
    ov::RemoteTensor tensor;
    ASSERT_THROW(tensor.get_params(), ov::Exception);
}

TEST(RemoteTensorOVTests, throwsOnGetDeviceName) {
    ov::RemoteTensor tensor;
    ASSERT_THROW(tensor.get_device_name(), ov::Exception);
}

TEST(RemoteTensorOVTests, remoteTensorFromEmptyTensorThrow) {
    ov::Tensor empty_tensor;
    ov::RemoteTensor remote_tensor;
    ASSERT_FALSE(empty_tensor.is<ov::RemoteTensor>());
    ASSERT_THROW(empty_tensor.as<ov::RemoteTensor>(), ov::Exception);
}

TEST(RemoteTensorOVTests, remoteTensorConvertToRemoteThrow) {
    ov::Tensor tensor{ov::element::f32, {1, 2, 3, 4}};
    ov::RemoteTensor remote_tensor;
    ASSERT_FALSE(tensor.is<ov::RemoteTensor>());
    ASSERT_THROW(tensor.as<ov::RemoteTensor>(), ov::Exception);
}

TEST(RemoteTensorOVTests, nestedRoiCopyAndOffset) {
    auto impl_a = std::make_shared<MockRemoteTensor>(ov::element::f32, ov::Shape{4, 3, 2, 5});
    auto impl_b = std::make_shared<MockRemoteTensor>(ov::element::f32, ov::Shape{4, 3, 2, 5});
    auto remote_a = ov::make_tensor(ov::SoPtr<ov::ITensor>(impl_a)).as<ov::RemoteTensor>();
    auto remote_b = ov::make_tensor(ov::SoPtr<ov::ITensor>(impl_b)).as<ov::RemoteTensor>();

    ov::RemoteTensor a1(remote_a, {1, 0, 0, 0}, {4, 3, 2, 5});
    ov::RemoteTensor a2(a1, {1, 1, 1, 1}, {3, 2, 2, 5});
    ov::RemoteTensor a3(a2, {0, 0, 0, 1}, {1, 1, 1, 3});  // total begin {2, 1, 1, 2}, shape {1, 1, 1, 2}

    ov::RemoteTensor b1(remote_b, {2, 1, 0, 0}, {4, 3, 2, 5});
    ov::RemoteTensor b2(b1, {1, 1, 0, 1}, {2, 2, 1, 3});  // total begin {3, 2, 0, 1}, shape {1, 1, 1, 2}

    const auto& s = impl_a->get_strides();
    const size_t off_a = 2 * s[0] + 1 * s[1] + 1 * s[2] + 2 * s[3];
    const size_t off_b = 3 * s[0] + 2 * s[1] + 1 * s[3];
    const ov::Shape shape{1, 1, 1, 2};

    EXPECT_EQ(ov::get_tensor_data_offset(*ov::get_tensor_impl(a3)._ptr), off_a);
    EXPECT_EQ(ov::get_tensor_data_offset(*ov::get_tensor_impl(b2)._ptr), off_b);
    EXPECT_THROW(ov::RemoteTensor(a1, {0, 0, 0, 0}, {4, 3, 2, 5}), ov::Exception);

    ov::Tensor host(ov::element::f32, shape);
    auto host_impl = ov::get_tensor_impl(host)._ptr;
    EXPECT_CALL(*impl_a, copy_to(host_impl, off_a, 0, shape)).Times(1);
    EXPECT_CALL(*impl_a, copy_from(std::shared_ptr<const ov::ITensor>(host_impl), 0, off_a, shape)).Times(2);
    EXPECT_CALL(*impl_a, copy_to(Property(&std::shared_ptr<ov::ITensor>::get, impl_b.get()), off_a, off_b, shape))
        .Times(1);
    EXPECT_CALL(*impl_b,
                copy_from(Property(&std::shared_ptr<const ov::ITensor>::get, impl_a.get()), off_a, off_b, shape))
        .Times(1);

    a3.copy_to(host);
    a3.copy_from(host);
    host.copy_to(a3);
    a3.copy_to(b2);
    b2.copy_from(a3);
}
