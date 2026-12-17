// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

#include "openvino/core/except.hpp"

namespace intel_npu::megakernel {

// The memory of a paged KV cache: every layer's cache is a list of pages, added as the context grows. A page is the K
// of its positions followed by the V of them, in one device-contiguous block, zeroed when added (a masked lane must be
// finite). The pool owns the pages, their growth and their limit; how a kernel finds a page is the kernel contract's,
// which is told of every page added (`Publish`).
class KvPool final {
public:
    using Alloc = std::function<void*(std::uint64_t bytes)>;  // zeroed, NPU-visible host memory
    using View = std::function<std::uint64_t(void* host)>;    // the device address of a pointer into such memory
    // A page of a layer was added: its index in the layer and the device address of its K.
    using Publish = std::function<void(std::size_t layer, std::uint64_t page, std::uint64_t address)>;

    KvPool(Alloc alloc,
           View view,
           Publish publish,
           std::uint32_t page,
           std::uint32_t maxPages,
           std::uint64_t kBytes,
           std::uint64_t vBytes)
        : m_alloc(std::move(alloc)),
          m_view(std::move(view)),
          m_publish(std::move(publish)),
          m_page(page),
          m_maxPages(maxPages),
          m_kBytes(kBytes),
          m_vBytes(vBytes) {}

    // Adds a layer with no page; returns its index.
    std::size_t addLayer() {
        m_pages.push_back(0);
        return m_pages.size() - 1;
    }

    // Adds, to every layer, the pages covering positions 0 .. positions - 1.
    void ensure(std::uint64_t positions) {
        const std::uint64_t need = (positions + m_page - 1) / m_page;
        OPENVINO_ASSERT(need <= m_maxPages,
                        "Megakernel: KV cache: ",
                        positions,
                        " positions need ",
                        need,
                        " pages, the kernels' directory holds ",
                        m_maxPages);
        const std::uint64_t pageBytes = m_kBytes + m_vBytes;
        for (std::size_t layer = 0; layer < m_pages.size(); ++layer) {
            if (m_pages[layer] >= need) {
                continue;
            }
            const std::uint64_t add = need - m_pages[layer];
            auto* run = static_cast<std::uint8_t*>(m_alloc(add * pageBytes));  // one allocation for the pages added now
            for (std::uint64_t i = 0; i < add; ++i) {
                std::uint8_t* k = run + i * pageBytes;
                const std::uint64_t address = m_view(k);
                OPENVINO_ASSERT(address != 0 && m_view(k + m_kBytes) == address + m_kBytes,
                                "Megakernel: KV cache: no contiguous device view of a page");
                m_publish(layer, m_pages[layer] + i, address);
            }
            m_pages[layer] = need;
            m_runs.emplace_back(run, add * pageBytes);
        }
    }

    // Zeroes every page added so far (a new conversation); the pages stay where they are.
    void zeroPages() {
        for (const auto& run : m_runs) {
            std::memset(run.first, 0, run.second);
        }
    }

private:
    Alloc m_alloc;
    View m_view;
    Publish m_publish;
    std::uint32_t m_page;
    std::uint32_t m_maxPages;
    std::uint64_t m_kBytes;
    std::uint64_t m_vBytes;
    std::vector<std::uint64_t> m_pages;  // per layer: the pages added
    std::vector<std::pair<std::uint8_t*, std::uint64_t>> m_runs;
};

}  // namespace intel_npu::megakernel
