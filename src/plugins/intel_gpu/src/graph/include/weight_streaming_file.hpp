// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "intel_gpu/runtime/event.hpp"
#include "weight_streaming.hpp"

// The operating system part of weight streaming from a file: unbuffered asynchronous reads of the streamed units. Only
// implemented on Windows; elsewhere make_file_source throws.
namespace cldnn::weight_streaming {

// Writes every unit to a new file in `dir` that is deleted when it is closed (or refers to units already in an imported
// blob) and releases the host copies. With a device slot, units worth up to `host_budget` bytes, spread evenly over the
// order, stay in pinned host memory instead.
std::shared_ptr<state::file_source> make_file_source(program& p, state& s, const std::string& dir, bool direct, size_t slot_bytes, uint64_t host_budget);

// The event that a file read sets when its unit has arrived; only the host waits for it, so it is not an OpenCL event.
event::ptr make_ready_event(stream& compute);

// Set once the compute queue has filled `flag` with `generation`; checked by reading host memory, without the driver.
event::ptr make_flag_event(memory::ptr flag, uint8_t generation);

// Queues the read of `unit` into `slot`; `ready` is set when it has arrived, once `slot_free` has been set.
void post_unit(state::file_source& file, size_t unit, size_t slot, event::ptr slot_free, event::ptr ready);

// Blocks until `ready` is set, and throws when the read failed.
void wait_unit(state::file_source& file, const event::ptr& ready);

// Bytes of a unit as they are in the file, for the export; the unit stays cached for the next constants of the same unit.
const char* file_exported_bytes(state::file_source& file, size_t unit, size_t offset);

// Model pages that were read once leave the working set and stay reclaimable.
void release_pages(const void* ptr, size_t bytes);

}  // namespace cldnn::weight_streaming
