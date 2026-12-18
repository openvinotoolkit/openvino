// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace intel_npu {

/**
 * @brief The direction of a level zero memory allocation. It is only reported in the memory allocation logs.
 * @details input and output are the memory of a tensor of a network port, input_output is the memory of a tensor that
 * is bound to a port as both. user_tensor is the memory of a tensor provided by the user and imported into the level
 * zero context; whether it is an input or an output is not known there. unknown is anything else. Where the memory
 * comes from is told by the allocation name.
 */
enum class memory_purpose : uint8_t { unknown = 0, input, output, input_output, user_tensor };

const char* memory_purpose_to_string(memory_purpose purpose);

/**
 * @brief The family of an allocation name, it is the first part of the name. Adding a value changes the log format.
 */
enum class name_origin : uint8_t {
    port,             // tensor bound to a network port, allocated or imported by the plugin
    port_list,        // one item of a list of user tensors on the same port
    variable_state,   // variable state of a network
    weightless_init,  // init schedule buffer of a weightless graph
    remote_l0,        // remote tensor, memory allocated in the level zero context
    remote_shared,    // remote tensor, memory imported from a shared handle
    remote_mmap,      // remote tensor, memory imported from a memory-mapped file
    remote_cpu_va,    // remote tensor, memory imported from a CPU virtual address
    remote_file,      // remote tensor, memory filled with the data copied from a file
    other             // anything else; the label must say what it is
};

const char* name_origin_to_string(name_origin origin);

/**
 * @brief Name of a level zero memory allocation, it is only reported in the memory allocation logs.
 * @details The format of all the names is:
 *     <origin>:<label>[:<dtype>[<d0,d1,...>]][#<index>]
 * The label is a port name, a variable state name or a caller-supplied tag; it is sanitized to [A-Za-z0-9_./-] and
 * truncated to MAX_LABEL_LENGTH characters. An empty label is replaced by "-".
 * The only way to build a name is make(), which returns an empty name if the info logs are not printed: an empty name
 * is never reported, so nothing is built unless it is going to be logged.
 */
class AllocationName final {
public:
    static constexpr size_t MAX_LABEL_LENGTH = 128;

    /**
     * @brief True if the names are built, which means the info logs are printed. When it is false make() returns an
     * empty name, so the arguments of the name need not be prepared.
     */
    static bool is_enabled();

    /**
     * @brief The name of an allocation which was not given one: "other:-", so it is easy to find in the logs.
     */
    AllocationName();

    /**
     * @brief Builds the name <origin>:<label>[#<index>].
     * @param index Index of the item of a list or of an init schedule.
     */
    static AllocationName make(name_origin origin, std::string_view label, std::optional<size_t> index = std::nullopt);

    /**
     * @brief Builds the name <origin>:<label>:<dtype>[<d0,d1,...>][#<index>]. A scalar shape is reported as [].
     * @param type_name Name of the element type, for example "f32".
     */
    static AllocationName make(name_origin origin,
                               std::string_view label,
                               std::string_view type_name,
                               std::span<const size_t> shape,
                               std::optional<size_t> index = std::nullopt);

    /**
     * @brief Replaces the type and the shape of a name which has them, so the name follows a tensor that is
     * reallocated with a new shape. An empty name and a name without a type and a shape are left unchanged.
     */
    void set_type_and_shape(std::string_view type_name, std::span<const size_t> shape);

    const std::string& str() const;

    /**
     * @brief True if the name was not built because the info logs are not printed.
     */
    bool empty() const;

private:
    explicit AllocationName(std::string value);

    std::string _value;
};

/**
 * @brief Describes a level zero memory allocation. It is only reported in the memory allocation logs.
 * @details The name can only be obtained from AllocationName::make(), there is no way to build it from a string. A
 * default info is reported as an unknown purpose with the name "other:-".
 */
struct AllocationInfo {
    AllocationInfo() = default;
    AllocationInfo(const memory_purpose allocation_purpose, AllocationName allocation_name)
        : purpose(allocation_purpose),
          name(std::move(allocation_name)) {}

    memory_purpose purpose = memory_purpose::unknown;
    AllocationName name;
};

}  // namespace intel_npu
