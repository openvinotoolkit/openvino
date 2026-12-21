// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>

#include "megakernel/manifest/manifest.hpp"

// Launch layout 3 (model.json version 3; the npu_dsl repository's runtime/contract/launch_layout.hpp is the kernel side):
// a launch passes six u64 words,
//   [0] step: position | n_tokens << 32   [1] flags (bit 0 want_logits)
//   [2] the Bind of the kernel (package)  [3] the Scratch arena (package)  [4] the session's State  [5] the session's Io
// and the Bind is u64 words: word 0 the kernel's layout signature, then one word per BindEntry of the manifest. The low 3
// bits of a word are its tag: an address word is absolute (0), Scratch- (1), State- (2) or Io-relative (3), or the u64
// stored at an Io offset (4); a field word is a constant (0, value << 3), the step's position (1) or n_tokens (2), a flag
// bit (3, bit << 3) or the first u32 of the buffer whose address is stored at an Io offset (4).
namespace intel_npu::megakernel::launch_words {

constexpr std::size_t kLaunchWords = 6;
constexpr std::size_t kStep = 0, kFlags = 1, kBind = 2, kScratch = 3, kState = 4, kIo = 5;
constexpr std::uint64_t kWantLogits = 1;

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
    case BindTag::Position:
        return 1;
    case BindTag::NTokens:
        return 2;
    case BindTag::Flag:
        return (std::uint64_t(entry.bit) << 3) | 3;
    case BindTag::InputU32:
        return entry.offset | 4;
    }
    return 0;
}

inline std::uint64_t stepWord(std::size_t pos, std::size_t n) {
    return std::uint64_t(static_cast<std::uint32_t>(pos)) | (std::uint64_t(static_cast<std::uint32_t>(n)) << 32);
}

}  // namespace intel_npu::megakernel::launch_words
