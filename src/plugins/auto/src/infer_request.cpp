// Copyright (C) 2018-2027 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "infer_request.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <string>
#include <utility>

#include "itt.hpp"
#include "openvino/core/except.hpp"
#include "openvino/runtime/iremote_tensor.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/profiling_info.hpp"
#include "openvino/runtime/tensor.hpp"
#include "plugin.hpp"

using Time = std::chrono::high_resolution_clock;

namespace {

void allocate_tensor_impl(ov::SoPtr<ov::ITensor>& tensor, const ov::element::Type& element_type, const ov::Shape& shape) {
    if (!tensor || tensor->get_element_type() != element_type) {
        tensor = ov::make_tensor(element_type, shape);
    } else {
        tensor->set_shape(shape);
    }
}

}  // namespace

ov::auto_plugin::InferRequest::InferRequest(const std::shared_ptr<const ov::auto_plugin::CompiledModel>& model,
                                            const SoAsyncInferRequest& request_to_share_tensors_with)
    : ov::ISyncInferRequest(model),
      m_shared_request(request_to_share_tensors_with) {
    if (!m_shared_request) {
        // Allocate input/output tensors
        for (const auto& input : get_inputs()) {
            allocate_tensor(input, [input](ov::SoPtr<ov::ITensor>& tensor) {
                // Can add a check to avoid double work in case of shared tensors
                allocate_tensor_impl(tensor,
                                    input.get_element_type(),
                                    input.get_partial_shape().is_dynamic() ? ov::Shape{0} : input.get_shape());
            });
        }
        for (const auto& output : get_outputs()) {
            allocate_tensor(output, [output](ov::SoPtr<ov::ITensor>& tensor) {
                // Can add a check to avoid double work in case of shared tensors
                allocate_tensor_impl(tensor,
                                    output.get_element_type(),
                                    output.get_partial_shape().is_dynamic() ? ov::Shape{0} : output.get_shape());
            });
        }
    } else {
        for (const auto& input : get_inputs()) {
            auto tensor = m_shared_request->get_tensor(input);
            if (!tensor._so) {
                tensor._so = m_shared_request._so;
            }
            ov::ISyncInferRequest::set_tensor(input, tensor);
        }
        const auto& outputs = get_outputs();
        for (size_t i = 0; i < outputs.size(); ++i) {
            // an output connected to an input is the input tensor unless it is set by the user
            if (!get_passthrough_input(i)) {
                auto tensor = m_shared_request->get_tensor(outputs[i]);
                if (!tensor._so) {
                    tensor._so = m_shared_request._so;
                }
                ov::ISyncInferRequest::set_tensor(outputs[i], tensor);
            }
        }
    }
}


const ov::auto_plugin::SoAsyncInferRequest& ov::auto_plugin::InferRequest::get_shared_request() {
    return m_shared_request;
}

void ov::auto_plugin::InferRequest::set_scheduled_profiling_info(std::vector<ov::ProfilingInfo> info) {
    m_scheduled_profiling_info = std::move(info);
    m_scheduled_profiling_error = nullptr;
}

void ov::auto_plugin::InferRequest::set_scheduled_request(SoAsyncInferRequest request) {
    m_scheduled_request = std::move(request);
}

void ov::auto_plugin::InferRequest::reset_scheduled_profiling() {
    m_scheduled_request = {};
    m_scheduled_profiling_info.reset();
    m_scheduled_profiling_error = nullptr;
}

void ov::auto_plugin::InferRequest::set_scheduled_profiling_error(std::exception_ptr error) {
    m_scheduled_profiling_info.reset();
    m_scheduled_profiling_error = std::move(error);
}

void ov::auto_plugin::InferRequest::set_tensors_to_another_request(const SoAsyncInferRequest& req) {
    for (const auto &it : get_inputs()) {
        // this request is already in BUSY state, so using the internal functions safely
        auto tensor = get_tensor(it);
        bool is_remote  = std::dynamic_pointer_cast<ov::IRemoteTensor>(tensor._ptr) ||
            std::dynamic_pointer_cast<ov::IRemoteTensor>(req->get_tensor(it)._ptr);
        // another tensor can have the same address but other shape or strides
        if (is_remote || req->get_tensor(it)._ptr != tensor._ptr)
            req->set_tensor(it, tensor);
    }
    const auto& outputs = get_outputs();
    for (size_t i = 0; i < outputs.size(); ++i) {
        const auto& it = outputs[i];
        // this request is already in BUSY state, so using the internal functions safely
        auto tensor = get_tensor(it);
        auto type = tensor->get_element_type();
        bool is_remote  = std::dynamic_pointer_cast<ov::IRemoteTensor>(tensor._ptr) ||
            std::dynamic_pointer_cast<ov::IRemoteTensor>(req->get_tensor(it)._ptr);
        if (is_remote || req->get_tensor(it)._ptr != tensor._ptr) {
            // temp workaround for NMS-like operations been converted to static shape with upper bound in gpu plugin
            // an output connected to an input has the input shape
            if (it.get_partial_shape().is_dynamic() && req->get_tensor(it)->get_size() != 0 &&
                !get_passthrough_input(i) && (is_remote || req->get_tensor(it)->data(type) != tensor->data(type)))
                tensor->set_shape(req->get_tensor(it)->get_shape());
            req->set_tensor(it, tensor);
        }
    }
}

void ov::auto_plugin::InferRequest::set_tensor(const ov::Output<const ov::Node>& port, const ov::SoPtr<ov::ITensor>& tensor) {
    if (m_shared_request)
        m_shared_request->set_tensor(port, tensor);
    ov::ISyncInferRequest::set_tensor(port, tensor);
}


void ov::auto_plugin::InferRequest::infer() {
    OPENVINO_NOT_IMPLEMENTED;
}

std::vector<ov::ProfilingInfo> ov::auto_plugin::InferRequest::get_profiling_info() const {
    if (m_shared_request)
        return m_shared_request->get_profiling_info();
    if (m_scheduled_profiling_error)
        std::rethrow_exception(m_scheduled_profiling_error);
    if (m_scheduled_profiling_info)
        return *m_scheduled_profiling_info;
    if (m_scheduled_request)
        return m_scheduled_request->get_profiling_info();
    OPENVINO_NOT_IMPLEMENTED;
}

ov::auto_plugin::InferRequest::~InferRequest() = default;

std::vector<ov::SoPtr<ov::IVariableState>> ov::auto_plugin::InferRequest::query_state() const {
    if (m_shared_request) {
        auto states = m_shared_request->query_state();
        for (auto&& state : states) {
            if (!state._so) {
                state._so = m_shared_request._so;
            }
        }
        return states;
    }
    OPENVINO_NOT_IMPLEMENTED;
}
