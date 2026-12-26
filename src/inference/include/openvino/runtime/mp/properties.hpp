// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief A header for properties of the Model Parallel plugin, which runs one model on the devices listed
 *        in the device name "MP:<devices>". To use in set_property, compile_model, import_model, get_property
 *        methods
 *
 * @file openvino/runtime/mp/properties.hpp
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <istream>
#include <ostream>
#include <string>

#include "openvino/core/except.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov {

/**
 * @defgroup ov_runtime_mp_prop_cpp_api Model Parallel specific properties
 * @ingroup ov_runtime_cpp_api
 * Set of Model Parallel plugin specific properties.
 */

/**
 * @brief Namespace with Model Parallel plugin specific properties
 */
namespace mp {

/**
 * @brief How a model is split over the devices of the device name.
 * @ingroup ov_runtime_mp_prop_cpp_api
 */
enum class Parallelism : uint32_t {
    TENSOR = 0,    //!< Every layer is split over all devices, which work on the same token together
    PIPELINE = 1,  //!< Consecutive groups of layers on consecutive devices (not supported yet)
    DATA = 2,      //!< The whole model on every device, each serving its own requests (not supported yet)
};

/** @cond INTERNAL */
inline std::ostream& operator<<(std::ostream& os, const Parallelism& parallelism) {
    switch (parallelism) {
    case Parallelism::TENSOR:
        return os << "TENSOR";
    case Parallelism::PIPELINE:
        return os << "PIPELINE";
    case Parallelism::DATA:
        return os << "DATA";
    default:
        OPENVINO_THROW("Unsupported parallelism value");
    }
}

inline std::istream& operator>>(std::istream& is, Parallelism& parallelism) {
    std::string str;
    is >> str;
    if (str == "TENSOR") {
        parallelism = Parallelism::TENSOR;
    } else if (str == "PIPELINE") {
        parallelism = Parallelism::PIPELINE;
    } else if (str == "DATA") {
        parallelism = Parallelism::DATA;
    } else {
        OPENVINO_THROW("Unsupported parallelism: ", str);
    }
    return is;
}
/** @endcond */

/**
 * @brief The kind of parallelism. It has no default: compile_model() throws unless it is set, and the plugin's
 * get_property() returns an empty value until then. Only Parallelism::TENSOR is supported today.
 * @ingroup ov_runtime_mp_prop_cpp_api
 */
static constexpr Property<Parallelism> parallelism{"MP_PARALLELISM"};

/**
 * @brief Transport of the collectives between the devices. "AUTO" (the default) lets the device plugin choose; any
 * other name must be one the device plugin offers for the devices.
 * The names of each device plugin are listed in section "Communication Backends" of the MP plugin user
 * guide, src/plugins/mp/docs/USER_GUIDE.md.
 * @ingroup ov_runtime_mp_prop_cpp_api
 */
static constexpr Property<std::string> communication_backend{"MP_COMMUNICATION_BACKEND"};

/**
 * @brief Milliseconds a rank waits inside a collective before the whole group is aborted; 5000 by default. 0 waits
 * indefinitely; a negative value is rejected. An aborted group fails this and every later call on the compiled model.
 * @ingroup ov_runtime_mp_prop_cpp_api
 */
static constexpr Property<int64_t> communication_timeout_ms{"MP_COMMUNICATION_TIMEOUT_MS"};

/**
 * @brief Bytes of each rank's staging buffer, which the collectives copy through, allocated once with the compiled
 * model; larger payloads are split into chunks. 0 (the default) lets the staging buffer grow with the largest payload.
 * @ingroup ov_runtime_mp_prop_cpp_api
 */
static constexpr Property<uint64_t> communication_buffer_size{"MP_COMMUNICATION_BUFFER_SIZE"};

}  // namespace mp
}  // namespace ov
