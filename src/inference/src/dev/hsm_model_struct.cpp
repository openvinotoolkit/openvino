// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/hsm_model_struct.hpp"

#include "openvino/runtime/shared_buffer.hpp"

namespace ov::runtime::hsm {
inline namespace v1 {
std::optional<std::shared_ptr<ov::AlignedBuffer>> decode_model_struct(const Section& section) {
    if (const auto view = section.view(); !view.empty()) {
        // Non-owning, read-only wrap: the container's owner keeps the bytes alive.
        // CVS-201270: drop const_cast once a read-only IBuffer-based shared buffer is available.
        return std::make_shared<ov::SharedBuffer<std::nullptr_t>>(const_cast<std::byte*>(view.data()),
                                                                  view.size(),
                                                                  nullptr);
    }
    // AlignedBuffer is never empty, so an empty section must not reach the copy.
    if (section.size() != 0) {
        auto buffer = std::make_shared<ov::AlignedBuffer>(section.size());
        if (section.read(buffer->data())) {
            return buffer;
        }
    }
    return std::nullopt;
}

}  // namespace v1
}  // namespace ov::runtime::hsm
