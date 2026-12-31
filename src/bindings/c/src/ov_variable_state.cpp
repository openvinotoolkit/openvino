// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "openvino/c/ov_variable_state.h"

#include "common.h"

ov_status_e ov_variable_state_get_name(const ov_variable_state_t* state, char** name) {
    if (!state || !name) {
        return ov_status_e::INVALID_C_PARAM;
    }
    try {
        *name = str_to_char_array(state->object->get_name());
    }
    CATCH_OV_EXCEPTIONS
    return ov_status_e::OK;
}

ov_status_e ov_variable_state_get_state(const ov_variable_state_t* state, ov_tensor_t** tensor) {
    if (!state || !tensor) {
        return ov_status_e::INVALID_C_PARAM;
    }
    try {
        auto _tensor = std::make_unique<ov_tensor_t>();
        _tensor->object = std::make_shared<ov::Tensor>(state->object->get_state());
        *tensor = _tensor.release();
    }
    CATCH_OV_EXCEPTIONS
    return ov_status_e::OK;
}

ov_status_e ov_variable_state_set_state(ov_variable_state_t* state, const ov_tensor_t* tensor) {
    if (!state || !tensor) {
        return ov_status_e::INVALID_C_PARAM;
    }
    try {
        state->object->set_state(*tensor->object);
    }
    CATCH_OV_EXCEPTIONS
    return ov_status_e::OK;
}

ov_status_e ov_variable_state_reset(ov_variable_state_t* state) {
    if (!state) {
        return ov_status_e::INVALID_C_PARAM;
    }
    try {
        state->object->reset();
    }
    CATCH_OV_EXCEPTIONS
    return ov_status_e::OK;
}

void ov_variable_state_list_free(ov_variable_state_list_t* states) {
    if (!states) {
        return;
    }
    for (size_t i = 0; i < states->size; i++) {
        delete states->states[i];
    }
    delete[] states->states;
    states->states = nullptr;
    states->size = 0;
}
