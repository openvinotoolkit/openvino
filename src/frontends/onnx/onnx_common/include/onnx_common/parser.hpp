// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <onnx/onnx_pb.h>

#include <istream>
#include <string>

namespace ov::frontend::onnx::common {
using namespace ::ONNX_NAMESPACE;
/// \brief   Parses an ONNX model from a stream (representing for example a file)
///
/// \param   model_stream  Path to the file containing an ONNX model.
///
/// \return  The parsed in-memory representation of the ONNX model
ModelProto parse_from_istream(std::istream& model_stream);
}  // namespace ov::frontend::onnx::common
