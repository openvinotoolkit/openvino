// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "node/include/preprocess/preprocess_steps.hpp"

PreProcessSteps::PreProcessSteps(const Napi::CallbackInfo& info)
    : Napi::ObjectWrap<PreProcessSteps>(info),
      _preprocess_info(nullptr) {};

Napi::Function PreProcessSteps::get_class_constructor(Napi::Env env) {
    return DefineClass(env,
                       "PreProcessSteps",
                       {InstanceMethod("resize", &PreProcessSteps::resize),
                        InstanceMethod("convertElementType", &PreProcessSteps::convert_element_type),
                        InstanceMethod("convertLayout", &PreProcessSteps::convert_layout)});
}

Napi::Value PreProcessSteps::resize(const Napi::CallbackInfo& info) {
    if (info.Length() != 1 || !info[0].IsString()) {
        reportError(info.Env(), "Error in resize(). Wrong number of parameters.");
        return Napi::Value();
    }
    try {
        const auto& algorithm = js_to_cpp<ov::preprocess::ResizeAlgorithm>(info, 0);
        _preprocess_info->resize(algorithm);
    } catch (std::exception& e) {
        reportError(info.Env(), e.what());
    }
    return info.This();
}

Napi::Value PreProcessSteps::convert_element_type(const Napi::CallbackInfo& info) {
    try {
        OPENVINO_ASSERT(info.Length() <= 1, "Error in convertElementType(). Wrong number of parameters.");
        if (info.Length() == 0 || info[0].IsUndefined()) {
            // No type given: convert to the element type of the model's input.
            _preprocess_info->convert_element_type();
        } else {
            const auto type = js_to_cpp<ov::element::Type_t>(info, 0);
            _preprocess_info->convert_element_type(type);
        }
    } catch (std::exception& e) {
        reportError(info.Env(), e.what());
    }
    return info.This();
}

Napi::Value PreProcessSteps::convert_layout(const Napi::CallbackInfo& info) {
    try {
        OPENVINO_ASSERT(info.Length() == 1, "Error in convertLayout(). Wrong number of parameters.");
        if (info[0].IsString()) {
            const auto layout = js_to_cpp<ov::Layout>(info, 0);
            _preprocess_info->convert_layout(layout);
        } else if (info[0].IsArray() || info[0].IsTypedArray()) {
            const auto dims = js_to_cpp<std::vector<size_t>>(info, 0);
            _preprocess_info->convert_layout(std::vector<uint64_t>(dims.begin(), dims.end()));
        } else {
            OPENVINO_THROW("Error in convertLayout(). Argument must be a layout string or an array of numbers.");
        }
    } catch (std::exception& e) {
        reportError(info.Env(), e.what());
    }
    return info.This();
}

void PreProcessSteps::set_preprocess_info(ov::preprocess::PreProcessSteps& info) {
    _preprocess_info = &info;
}
