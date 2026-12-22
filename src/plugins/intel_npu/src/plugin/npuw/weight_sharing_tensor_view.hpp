// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "openvino/core/any.hpp"
#include "openvino/runtime/itensor.hpp"
#include "openvino/runtime/so_ptr.hpp"

namespace ov {
namespace npuw {
namespace weights {

// A shared weight seen in two ways over the same host memory:
// - the shared view: a host tensor over the memory of the shared weight (it owns that memory);
// - the remote tensor: the same memory imported into a device (optional: e.g. the device refused the import).
// The consumers keep using it as an ordinary host tensor:
// - data() and the metadata are served by the shared view (it must exist);
// - copy_to() is dispatched to the remote tensor if it exists, to the shared view otherwise;
// - set_tensor() must get the remote tensor if it exists: see select_tensor_for_device().
// TODO/REVIEW: strangler-fig towards the remote tensors adoption: the host readers replace data() with copy_to()
// one by one; once none reads data(), the shared view can be dropped and the remote tensor used alone.
class WeightSharingTensorView : public ov::ITensor {
public:
    WeightSharingTensorView(ov::SoPtr<ov::ITensor> shared_view,
                            ov::AnyMap shared_view_params,
                            ov::SoPtr<ov::ITensor> remote_tensor = {},
                            ov::AnyMap remote_tensor_params = {});

    void set_shape(ov::Shape shape) override;
    const ov::element::Type& get_element_type() const override;
    const ov::Shape& get_shape() const override;
    const ov::Strides& get_strides() const override;

    void* data() override;
    const void* data() const override;
    void* data_rw() override;
    void* data(const ov::element::Type& type) override;
    const void* data(const ov::element::Type& type) const override;
    void* data_rw(const ov::element::Type& type) override;

    void copy_to(const std::shared_ptr<ov::ITensor>& dst) const override;

    const ov::SoPtr<ov::ITensor>& get_shared_view() const {
        return m_shared_view;
    }
    const ov::AnyMap& get_shared_view_params() const {
        return m_shared_view_params;
    }
    bool has_remote_tensor() const {
        return static_cast<bool>(m_remote_tensor);
    }
    const ov::SoPtr<ov::ITensor>& get_remote_tensor() const {
        return m_remote_tensor;
    }
    const ov::AnyMap& get_remote_tensor_params() const {
        return m_remote_tensor_params;
    }

private:
    // Declared first: destroyed last, after the remote tensor which imports its memory
    ov::SoPtr<ov::ITensor> m_shared_view;
    ov::AnyMap m_shared_view_params;
    ov::SoPtr<ov::ITensor> m_remote_tensor;
    ov::AnyMap m_remote_tensor_params;
};

// The keys of the shared view parameters: the IDs of the shared weight in the weight sharing context
inline constexpr const char* shared_view_source_id_key = "NPUW_WEIGHT_SHARING_SOURCE_ID";
inline constexpr const char* shared_view_constant_id_key = "NPUW_WEIGHT_SHARING_CONSTANT_ID";

// True if the tensor is a WeightSharingTensorView with a remote tensor: the shared weight imported into a device
bool has_device_tensor(const ov::SoPtr<ov::ITensor>& tensor);

// The tensor to give to a device (set_tensor()): the remote tensor of a WeightSharingTensorView takes precedence over
// its shared view; any other tensor is returned as it is.
ov::SoPtr<ov::ITensor> select_tensor_for_device(const ov::SoPtr<ov::ITensor>& tensor);

// The WeightSharingTensorView behind a tensor, nullptr if it is not one
std::shared_ptr<WeightSharingTensorView> as_weight_sharing_tensor_view(const ov::SoPtr<ov::ITensor>& tensor);

}  // namespace weights
}  // namespace npuw
}  // namespace ov
