// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>

namespace intel_npu::megakernel::launch_abi {

// The launch ABI "compiler_list_v1" of a megakernel ELF (the DSL's runtime/contract/launch_abi.hpp): the NPU compiler
// launches the kernel as an ExternalKernel of a graph with one input, the launch list, and one output, a fence the
// kernel does not touch. The kernel's entry builds its parameters from the list.
//   launch list (u64 words): [0] the number of parameters, [1 + i] the device address of parameter i
// A graph tensor of an ExternalKernel is reached by DMA only (a SHAVE that loads from or stores to the address the
// compiler gives for one faults), so the config block, the layer table, the io buffers and the status area stay
// allocations of the device that the kernel reads and writes directly, and their addresses go in the list.
inline constexpr char kTag[] = "npudsl-launch-abi:compiler_list_v1";  // inside every ELF of this ABI
// "compiler_list_v2": the same list, read by a kernel of launch layout 3 (model.json version 3): six launch words, the
// list holds them as they are (step words, then the addresses of the Bind and of the Scratch, State and Io arenas).
inline constexpr char kTagV2[] = "npudsl-launch-abi:compiler_list_v2";
inline constexpr std::size_t kMaxParams = 128;

}  // namespace intel_npu::megakernel::launch_abi
