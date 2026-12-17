// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <vector>

namespace intel_npu::megakernel {

// How the megakernels find the pages of a paged KV cache: a directory per layer (the kernels' state tensor `KvDir`),
// 2 u32 per page, the device address of the page's K with the low word first, 0 for a page not added. The host writes
// an entry when a page is added; a kernel never writes the directory.
class PageDirectory final {
public:
    // A layer's directory (maxPages * 2 u32 in host-visible memory the kernels read), zeroed; returns the layer index.
    std::size_t addLayer(std::uint32_t* directory) {
        m_layers.push_back(directory);
        return m_layers.size() - 1;
    }

    void set(std::size_t layer, std::uint64_t page, std::uint64_t address) const {
        std::uint32_t* entry = m_layers[layer] + page * 2;
        entry[0] = static_cast<std::uint32_t>(address);
        entry[1] = static_cast<std::uint32_t>(address >> 32);
    }

private:
    std::vector<std::uint32_t*> m_layers;
};

}  // namespace intel_npu::megakernel
