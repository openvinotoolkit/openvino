// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/hsm_weights.hpp"

#include <utility>

#include "openvino/core/except.hpp"
#include "openvino/runtime/shared_buffer.hpp"

namespace ov::runtime::hsm {
inline namespace v1 {

WeightsEncoder::WeightsEncoder(Producer producer) : m_producer{std::move(producer)} {
    OPENVINO_ASSERT(m_producer, "HSM weights encoder requires a producer");
}

void WeightsEncoder::encode(const SectionSink& sink) const {
    SinkStreamBuf buf{sink};
    std::ostream out{&buf};
    m_producer(out);
    out.flush();
    OPENVINO_ASSERT(out.good(), "HSM weights producer failed to write the weights");
}

std::optional<std::shared_ptr<ov::AlignedBuffer>> decode_weights(const Section& section,
                                                                 std::shared_ptr<ov::AlignedBuffer> source_blob) {
    if (section.size() == 0) {
        return std::shared_ptr<ov::AlignedBuffer>{};
    }
    if (const auto view = section.view(); source_blob && !view.empty()) {
        return std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
            const_cast<std::byte*>(view.data()),
            view.size(),
            std::move(source_blob));
    }
    auto buffer = std::make_shared<ov::AlignedBuffer>(section.size());
    return section.read(buffer->get_ptr()) ? std::optional(std::move(buffer)) : std::nullopt;
}

}  // namespace v1
}  // namespace ov::runtime::hsm
