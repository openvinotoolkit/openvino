// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <string>

#include "openvino/core/any.hpp"
#include "openvino/core/coordinate.hpp"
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
// - set_tensor() must get the remote tensor only on the device it was imported into: see select_tensor_for_device().
// NPUW binds this view to its sub-requests as it is. They are failsafe requests: they keep the view (get_tensor()
// returns it) and give their device request the tensor for its device. A device request which got the remote tensor
// returns it from get_tensor(), and IRemoteTensor::data() throws: never read a weight back from a device request.
// TODO/REVIEW: strangler-fig towards the remote tensors adoption: the host readers replace data() with copy_to()
// one by one; once none reads data(), the shared view can be dropped and the remote tensor used alone.
class WeightSharingTensorView;

// The tensor to give to a request running on `device`: the remote tensor of a WeightSharingTensorView if it was
// imported into that device, the WeightSharingTensorView itself otherwise (any device can read its host memory).
// Any other tensor is returned as it is.
// NPUW binds the WeightSharingTensorView itself to its sub-requests: they are all failsafe requests (see
// failsafe::CompiledModel), which select the tensor for the device they run on with this function.
// The only way to get the remote tensor: give it to a device request, never read it (IRemoteTensor::data() throws).
ov::SoPtr<ov::ITensor> select_tensor_for_device(const ov::SoPtr<ov::ITensor>& tensor, const std::string& device);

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
    const ov::AnyMap& get_remote_tensor_params() const {
        return m_remote_tensor_params;
    }

    // The slice [begin, end) of this shared weight: a WeightSharingTensorView over the slices (zero-copy) of both
    // tensors, keeping the owners of their memory (e.g. a MoE expert of a batched weight)
    ov::SoPtr<ov::ITensor> slice(const ov::Coordinate& begin, const ov::Coordinate& end) const;

private:
    // The remote tensor is not public: a host reader must never get it (IRemoteTensor::data() throws).
    // It is given to a device only by select_tensor_for_device().
    friend ov::SoPtr<ov::ITensor> select_tensor_for_device(const ov::SoPtr<ov::ITensor>& tensor,
                                                           const std::string& device);
    const ov::SoPtr<ov::ITensor>& get_remote_tensor() const {
        return m_remote_tensor;
    }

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

// The WeightSharingTensorView behind a tensor, nullptr if it is not one
std::shared_ptr<WeightSharingTensorView> as_weight_sharing_tensor_view(const ov::SoPtr<ov::ITensor>& tensor);

}  // namespace weights
}  // namespace npuw
}  // namespace ov
