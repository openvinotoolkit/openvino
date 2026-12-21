// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>

#include "megakernel/manifest/manifest.hpp"

// Launch layout 3 (model.json version 3; the npu_dsl repository's runtime/contract/launch_layout.hpp is the kernel side): a launch
// passes four addresses, the Bind of the kernel and the Scratch arena (the package's), the session's State and Io. The Bind is u64
// words: word 0 the kernel's layout signature, then one word per BindEntry of the manifest. The low 3 bits of a word are its tag:
// an address word is absolute (0), Scratch- (1), State- (2) or Io-relative (3), or the u64 stored at an Io offset (4); a field word
// (value << 3) is a constant (0), the u32 at an Io offset (1: a field of the region step) or the first u32 of the buffer whose address
// is at an Io offset (2).
namespace intel_npu::megakernel::launch_words {

constexpr std::size_t kLaunchParameters = 4;

// The Bind word of `entry`; `address` is the device address an absolute entry names (unused by the others).
inline std::uint64_t bindWord(const BindEntry& entry, std::uint64_t address) {
    switch (entry.tag) {
    case BindTag::Abs:
        return address;
    case BindTag::Scratch:
        return entry.offset | 1;
    case BindTag::State:
        return entry.offset | 2;
    case BindTag::Io:
        return entry.offset | 3;
    case BindTag::IoPtr:
        return entry.offset | 4;
    case BindTag::Const:
        return std::uint64_t(entry.value) << 3;
    case BindTag::IoU32:
        return (entry.offset << 3) | 1;
    case BindTag::InputU32:
        return (entry.offset << 3) | 2;
    }
    return 0;
}

}  // namespace intel_npu::megakernel::launch_words
