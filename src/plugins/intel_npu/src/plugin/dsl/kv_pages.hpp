// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "openvino/core/except.hpp"

namespace intel_npu::dsl {

// The host side of a paged KV cache (npu_dsl/lib/attention PagedKvCache): the host adds the pages a launch will touch.
//
// Every layer's cache is a list of pages, added as the context grows. A page holds K [kv_heads, page, D] then V^T
// [kv_heads * D, page] (fp16). The layer's directory (the kernels' state tensor `KvDir`: 2 u32 per page, the device
// address of the page (its K; the V^T follows the K's kBytes), low word first; 0 for a page not added) is what the
// kernels read. The host adds the pages (zeroed: a masked lane must be finite) and stores their addresses before the
// launch. A kernel never allocates and never writes the directory.
class KvPages final {
public:
    using Alloc = std::function<void*(std::uint64_t bytes)>;  // zeroed, NPU-visible host memory
    using View = std::function<std::uint64_t(void* host)>;    // the device address of a pointer into such memory

    KvPages(Alloc alloc,
            View view,
            std::uint32_t page,
            std::uint32_t maxPages,
            std::uint64_t kBytes,
            std::uint64_t vBytes)
        : m_alloc(std::move(alloc)),
          m_view(std::move(view)),
          m_page(page),
          m_maxPages(maxPages),
          m_kBytes(kBytes),
          m_vBytes(vBytes) {}

    // A layer's directory (maxPages * 2 u32 in host-visible memory the kernels read), zeroed.
    void addLayer(std::uint32_t* directory) {
        m_layers.push_back({directory, 0});
    }

    // Adds, to every layer, the pages covering positions 0 .. positions - 1.
    void ensure(std::uint64_t positions) {
        const std::uint64_t need = (positions + m_page - 1) / m_page;
        OPENVINO_ASSERT(need <= m_maxPages,
                        "DSL: KV cache: ",
                        positions,
                        " positions need ",
                        need,
                        " pages, the kernels' directory holds ",
                        m_maxPages);
        const std::uint64_t pageBytes = m_kBytes + m_vBytes;
        for (auto& layer : m_layers) {
            if (layer.pages >= need) {
                continue;
            }
            const std::uint64_t add = need - layer.pages;
            auto* run = static_cast<std::uint8_t*>(m_alloc(add * pageBytes));  // one allocation for the pages added now
            for (std::uint64_t i = 0; i < add; ++i) {
                std::uint8_t* k = run + i * pageBytes;
                std::uint32_t* entry = layer.directory + (layer.pages + i) * 2;
                const std::uint64_t address = m_view(k);
                OPENVINO_ASSERT(address != 0 && m_view(k + m_kBytes) == address + m_kBytes,
                                "DSL: KV cache: no contiguous device view of a page");
                entry[0] = static_cast<std::uint32_t>(address);
                entry[1] = static_cast<std::uint32_t>(address >> 32);
            }
            layer.pages = need;
            m_runs.emplace_back(run, add * pageBytes);
        }
    }

    // Zeroes every page added so far (a new conversation); the directories keep their entries.
    void zeroPages() {
        for (const auto& run : m_runs) {
            std::memset(run.first, 0, run.second);
        }
    }

private:
    struct Layer {
        std::uint32_t* directory;
        std::uint64_t pages;
    };

    Alloc m_alloc;
    View m_view;
    std::uint32_t m_page;
    std::uint32_t m_maxPages;
    std::uint64_t m_kBytes;
    std::uint64_t m_vBytes;
    std::vector<Layer> m_layers;
    std::vector<std::pair<std::uint8_t*, std::uint64_t>> m_runs;
};

}  // namespace intel_npu::dsl
