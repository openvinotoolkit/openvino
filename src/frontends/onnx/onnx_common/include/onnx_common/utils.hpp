// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <onnx/onnx_pb.h>

#include "openvino/core/partial_shape.hpp"
#include "openvino/core/type/element_type.hpp"

namespace ov::frontend::onnx::common {
using ::ONNX_NAMESPACE::TensorProto_DataType;
using ::ONNX_NAMESPACE::TensorShapeProto;

/// \brief Returns size of an ONNX data type in bytes.
///
/// \param onnx_type Number assigned to an ONNX data type in the TensorProto_DataType enum.
///
size_t get_onnx_data_size(int32_t onnx_type);

/// \brief Returns a OpenVINO data type corresponding to an ONNX type.
///
/// \param onnx_type An element of TensorProto_DataType enum which determines an ONNX type.
///
ov::element::Type_t onnx_to_ov_data_type(const TensorProto_DataType& onnx_type);

/// \brief Returns an ONNX data type corresponding to a OpenVINO data type.
///
/// \param ov_type An element of  ov::element::Type_t enum class which determines a OpenVINO data
/// type.
///
TensorProto_DataType ov_to_onnx_data_type(const ov::element::Type_t& ov_type);

}  // namespace ov::frontend::onnx::common
