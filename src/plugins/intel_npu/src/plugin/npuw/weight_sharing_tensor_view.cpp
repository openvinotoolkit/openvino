// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "weight_sharing_tensor_view.hpp"

#include "logging.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/iremote_tensor.hpp"

namespace ov {
namespace npuw {
namespace weights {

WeightSharingTensorView::WeightSharingTensorView(ov::SoPtr<ov::ITensor> shared_view,
                                                 ov::AnyMap shared_view_params,
                                                 ov::SoPtr<ov::ITensor> remote_tensor,
                                                 ov::AnyMap remote_tensor_params)
    : m_shared_view(std::move(shared_view)),
      m_shared_view_params(std::move(shared_view_params)),
      m_remote_tensor(std::move(remote_tensor)),
      m_remote_tensor_params(std::move(remote_tensor_params)) {
    NPUW_ASSERT(m_shared_view && "WeightSharingTensorView requires the shared view");
    if (m_remote_tensor) {
        NPUW_ASSERT(m_remote_tensor->get_element_type() == m_shared_view->get_element_type() &&
                    m_remote_tensor->get_shape() == m_shared_view->get_shape() &&
                    "WeightSharingTensorView: the remote tensor must describe the shared view");
    }
}

void WeightSharingTensorView::set_shape(ov::Shape shape) {
    // A weight has a fixed shape, both tensors view memory of that size
    OPENVINO_ASSERT(shape == get_shape(), "WeightSharingTensorView: the shape of a shared weight cannot change");
}

const ov::element::Type& WeightSharingTensorView::get_element_type() const {
    return m_shared_view->get_element_type();
}

const ov::Shape& WeightSharingTensorView::get_shape() const {
    return m_shared_view->get_shape();
}

const ov::Strides& WeightSharingTensorView::get_strides() const {
    return m_shared_view->get_strides();
}

void* WeightSharingTensorView::data() {
    return m_shared_view->data();
}

const void* WeightSharingTensorView::data() const {
    return static_cast<const ov::ITensor&>(*m_shared_view).data();
}

void* WeightSharingTensorView::data_rw() {
    return m_shared_view->data_rw();
}

void* WeightSharingTensorView::data(const ov::element::Type& type) {
    return m_shared_view->data(type);
}

const void* WeightSharingTensorView::data(const ov::element::Type& type) const {
    return static_cast<const ov::ITensor&>(*m_shared_view).data(type);
}

void* WeightSharingTensorView::data_rw(const ov::element::Type& type) {
    return m_shared_view->data_rw(type);
}

void WeightSharingTensorView::copy_to(const std::shared_ptr<ov::ITensor>& dst) const {
    if (m_remote_tensor) {
        m_remote_tensor->copy_to(dst);
        return;
    }
    m_shared_view->copy_to(dst);
}

std::shared_ptr<WeightSharingTensorView> as_weight_sharing_tensor_view(const ov::SoPtr<ov::ITensor>& tensor) {
    return std::dynamic_pointer_cast<WeightSharingTensorView>(tensor._ptr);
}

bool has_device_tensor(const ov::SoPtr<ov::ITensor>& tensor) {
    const auto view = as_weight_sharing_tensor_view(tensor);
    return view && view->has_remote_tensor();
}

ov::SoPtr<ov::ITensor> select_tensor_for_device(const ov::SoPtr<ov::ITensor>& tensor) {
    return has_device_tensor(tensor) ? as_weight_sharing_tensor_view(tensor)->get_remote_tensor() : tensor;
}

namespace {
// The device without its ID: "NPU.1" -> "NPU"
std::string device_family(const std::string& device) {
    return device.substr(0, device.find('.'));
}
}  // namespace

ov::SoPtr<ov::ITensor> select_tensor_for_device(const ov::SoPtr<ov::ITensor>& tensor, const std::string& device) {
    if (!has_device_tensor(tensor)) {
        return tensor;
    }
    const auto& remote_tensor = as_weight_sharing_tensor_view(tensor)->get_remote_tensor();
    const auto remote = std::dynamic_pointer_cast<ov::IRemoteTensor>(remote_tensor._ptr);
    if (remote && !device.empty() && device_family(remote->get_device_name()) == device_family(device)) {
        return remote_tensor;
    }
    return tensor;
}

void set_weight_tensor(const ov::SoPtr<ov::IAsyncInferRequest>& request,
                       const ov::Output<const ov::Node>& port,
                       const ov::SoPtr<ov::ITensor>& tensor) {
    if (!has_device_tensor(tensor)) {
        request->set_tensor(port, tensor);
        return;
    }
    const auto& compiled_model = request->get_compiled_model();
    const bool selects_itself = dynamic_cast<const SelectsWeightSharingTensors*>(compiled_model.get()) != nullptr;
    request->set_tensor(port, selects_itself ? tensor : select_tensor_for_device(tensor));
}

}  // namespace weights
}  // namespace npuw
}  // namespace ov
