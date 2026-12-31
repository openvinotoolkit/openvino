// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <napi.h>

#include "node/include/errors.hpp"
#include "node/include/helper.hpp"
#include "openvino/core/preprocess/preprocess_steps.hpp"

class PreProcessSteps : public Napi::ObjectWrap<PreProcessSteps> {
public:
    PreProcessSteps(const Napi::CallbackInfo& info);

    static Napi::Function get_class_constructor(Napi::Env env);

    Napi::Value resize(const Napi::CallbackInfo& info);

    /**
     * @brief Adds a convert element type step. Without an argument, converts to the model input's element type.
     * @param info Contains an optional element type (ov.element value or string, e.g. "f32").
     * @return This PreProcessSteps object, to allow chaining.
     */
    Napi::Value convert_element_type(const Napi::CallbackInfo& info);

    /**
     * @brief Adds a convert layout step (a transpose from the tensor layout to the target layout).
     * @param info Contains a destination layout string (e.g. "NCHW") or an array of axis indices (e.g. [0, 3, 1, 2]).
     * @return This PreProcessSteps object, to allow chaining.
     */
    Napi::Value convert_layout(const Napi::CallbackInfo& info);

    void set_preprocess_info(ov::preprocess::PreProcessSteps& info);

private:
    ov::preprocess::PreProcessSteps* _preprocess_info;
};
