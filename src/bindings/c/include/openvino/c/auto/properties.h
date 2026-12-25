// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief This is a specified header file for auto plugin's properties
 *
 * @file properties.h
 */

#pragma once
#include "openvino/c/ov_common.h"

/**
 * @brief Read-write property<string> for setting that enables performance improvement by binding
 * buffer to hw infer request
 * @ingroup ov_property_c_api
 */
OPENVINO_C_VAR(const char*)
ov_property_key_intel_auto_device_bind_buffer;

/**
 * @brief Read-write property<string> to enable/disable CPU as accelerator (or helper device) at the beginning
 * @ingroup ov_property_c_api
 */
OPENVINO_C_VAR(const char*)
ov_property_key_intel_auto_enable_startup_fallback;

/**
 * @brief Read-write property<string> to enable/disable runtime fallback to other devices when infer fails
 * @ingroup ov_property_c_api
 */
OPENVINO_C_VAR(const char*)
ov_property_key_intel_auto_enable_runtime_fallback;

/**
 * @brief Read-write property<string> to enable/disable background cache warm-up for other eligible AUTO candidate
 * devices. Pass the string value "YES" or "NO". Requires ov::cache_dir or ov::cache_path and model caching support on
 * every candidate; the property is ignored in cumulative throughput mode or when a cache blob ID is set. If no other
 * candidate device exists, the cache requirements are validated first, so a missing cache location still throws, and
 * the property is then ignored with startup/runtime fallbacks unchanged.
 * When active, startup and runtime fallbacks are disabled for this compile, so a warmed CPU blob is consumed only
 * when CPU is selected: by a later compile_model call or by the dynamic device selection.
 * @ingroup ov_property_c_api
 */
OPENVINO_C_VAR(const char*)
ov_property_key_intel_auto_compile_for_all;