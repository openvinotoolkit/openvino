// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief This is a header file for the ov_variable_state C API, which is a C wrapper for ov::VariableState class.
 * A variable state holds the value of a model variable (e.g. a KV-cache) between inferences of an infer request.
 * @file ov_variable_state.h
 */

#pragma once

#include "openvino/c/ov_common.h"
#include "openvino/c/ov_tensor.h"

/**
 * @struct ov_variable_state_t
 * @ingroup ov_variable_state_c_api
 * @brief type define ov_variable_state_t from ov_variable_state
 */
typedef struct ov_variable_state ov_variable_state_t;

/**
 * @struct ov_variable_state_list_t
 * @ingroup ov_variable_state_c_api
 * @brief A list of variable states of an infer request. The list owns the states.
 */
typedef struct {
    ov_variable_state_t** states;  //!< The array of variable states
    size_t size;                   //!< The number of variable states
} ov_variable_state_list_t;

/**
 * @brief Get the name of the variable state. It is the `variable_id` of the corresponding ReadValue.
 * @ingroup ov_variable_state_c_api
 * @param state A pointer to the ov_variable_state_t.
 * @param name The name of the state. Release it with ov_free().
 * @return Status code of the operation: OK(0) for success.
 */
OPENVINO_C_API(ov_status_e)
ov_variable_state_get_name(const ov_variable_state_t* state, char** name);

/**
 * @brief Get the current value of the variable state.
 * @ingroup ov_variable_state_c_api
 * @param state A pointer to the ov_variable_state_t.
 * @param tensor A pointer to the newly created tensor holding the state. Release it with ov_tensor_free().
 * @return Status code of the operation: OK(0) for success.
 */
OPENVINO_C_API(ov_status_e)
ov_variable_state_get_state(const ov_variable_state_t* state, ov_tensor_t** tensor);

/**
 * @brief Set the value of the variable state for the next inference.
 * @ingroup ov_variable_state_c_api
 * @param state A pointer to the ov_variable_state_t.
 * @param tensor A pointer to the tensor with the new value.
 * @return Status code of the operation: OK(0) for success.
 */
OPENVINO_C_API(ov_status_e)
ov_variable_state_set_state(ov_variable_state_t* state, const ov_tensor_t* tensor);

/**
 * @brief Reset the variable state to the default value of the corresponding ReadValue.
 * @ingroup ov_variable_state_c_api
 * @param state A pointer to the ov_variable_state_t.
 * @return Status code of the operation: OK(0) for success.
 */
OPENVINO_C_API(ov_status_e)
ov_variable_state_reset(ov_variable_state_t* state);

/**
 * @brief Release the list and every variable state it owns. The states must not be used afterwards.
 * @ingroup ov_variable_state_c_api
 * @param states A pointer to the ov_variable_state_list_t to free memory.
 */
OPENVINO_C_API(void)
ov_variable_state_list_free(ov_variable_state_list_t* states);
