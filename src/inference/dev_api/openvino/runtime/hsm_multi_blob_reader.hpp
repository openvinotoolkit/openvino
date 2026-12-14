// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <istream>
#include <iterator>
#include <optional>
#include <utility>
#include <vector>

#include "openvino/runtime/common.hpp"
#include "openvino/runtime/hsm_format.hpp"
#include "openvino/runtime/hsm_reader.hpp"

namespace ov::runtime::hsm {
inline namespace v1 {

/**
 * @brief Reads the shared context of a multi-blob file from a stream or a buffer. On open, it scans the
 * containers (each starting at an `ov::util::min_page_alignment` boundary) and keeps a #Reader for every
 * #BlobMagic::multi one; model blobs are skipped.
 *
 * The scan stops at the first unrecognized header: zero padding, a rolled-back blob, the end of the data.
 */
class OPENVINO_RUNTIME_API MultiBlobReader {
public:
    /**
     * @brief Opens a multi-blob file whose first container starts at the current position of @p stream.
     * @param stream Must be seekable and stay valid for the lifetime of the reader.
     * @return std::nullopt if @p stream is not usable, or a shared-context container is corrupt.
     */
    static std::optional<MultiBlobReader> open(std::istream& stream);

    /**
     * @brief Opens a multi-blob file whose first container starts at @p data.
     * @param data Must stay valid for the lifetime of the reader.
     * @param size Size of @p data in bytes.
     * @return std::nullopt if @p data is null while @p size isn't 0, or a shared-context container is corrupt.
     */
    static std::optional<MultiBlobReader> open(const std::byte* data, size_t size);

    /// @overload uint8_t variant of open(const std::byte*, size_t).
    static std::optional<MultiBlobReader> open(const uint8_t* data, size_t size);

    MultiBlobReader(const MultiBlobReader&) = delete;
    MultiBlobReader& operator=(const MultiBlobReader&) = delete;
    MultiBlobReader(MultiBlobReader&&) noexcept = default;
    MultiBlobReader& operator=(MultiBlobReader&&) noexcept = default;

    /**
     * @brief Runs @p decoder over every #shared_context_tag section of #any_device_id, in all shared-context
     * containers, in file order; other sections are ignored.
     * @return The decoded values; the ones @p decoder rejects are left out.
     */
    template <typename T>
    std::vector<T> decode_shared_context(const SectionDecoder<T>& decoder) const {
        std::vector<T> result;
        for (const auto& context : m_contexts) {
            auto decoded = context.decode_all(Tags::shared_context, decoder);
            result.insert(result.end(),
                          std::make_move_iterator(decoded.begin()),
                          std::make_move_iterator(decoded.end()));
        }
        return result;
    }

private:
    explicit MultiBlobReader(std::vector<Reader> contexts) noexcept : m_contexts(std::move(contexts)) {}

    std::vector<Reader> m_contexts;  //!< One per shared-context container, in file order.
};

}  // namespace v1
}  // namespace ov::runtime::hsm
