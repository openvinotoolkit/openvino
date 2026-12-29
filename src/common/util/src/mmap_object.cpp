// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/util/mmap_object.hpp"

namespace ov {

const util::MemoryProperties& MappedMemory::get_properties() const noexcept {
    static const util::MemoryProperties instance{};
    return instance;
}

}  // namespace ov
