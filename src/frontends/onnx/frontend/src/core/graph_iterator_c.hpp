// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/frontend/onnx/graph_iterator.h"
#include "openvino/frontend/onnx/graph_iterator.hpp"

namespace ov::frontend::onnx {

/// \brief Returns true if a C graph iterator handle can be loaded: non-NULL, supported version, complete function
/// table. Does not take ownership.
bool is_supported_graph_iterator(const ov_onnx_graph_iterator_t* handle);

/// \brief Wraps a C graph iterator in the C++ GraphIterator interface.
/// Takes ownership of handle->ctx: api->release(ctx) is called once the returned iterator and every decoder obtained
/// from it are destroyed, or before this function throws.
GraphIterator::Ptr make_graph_iterator(const ov_onnx_graph_iterator_t* handle);

}  // namespace ov::frontend::onnx
