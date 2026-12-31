// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief Symbol visibility of the runtime extension developer API.
 *
 * EXPERIMENTAL: the developer API of the runtime extension is guaranteed for the current OpenVINO release and the
 * previous one (N-1) only. Use it with the runtime extension library of the same OpenVINO version.
 *
 * @file visibility.hpp
 */

#pragma once

#if defined(_WIN32)
#    ifdef OPENVINO_RUNTIME_EXTENSION_EXPORTS  // defined only while building the runtime extension library
#        define OV_RUNTIME_EXTENSION_API __declspec(dllexport)
#    else
#        define OV_RUNTIME_EXTENSION_API __declspec(dllimport)
#    endif
#else
#    define OV_RUNTIME_EXTENSION_API __attribute__((visibility("default")))
#endif
