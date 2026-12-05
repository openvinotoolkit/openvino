// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "node/include/preprocess/pre_post_process_wrap.hpp"

#include "node/include/errors.hpp"
#include "node/include/helper.hpp"
#include "node/include/model_wrap.hpp"
#include "node/include/preprocess/input_info.hpp"
#include "node/include/preprocess/output_info.hpp"
#include "node/include/type_validation.hpp"

PrePostProcessorWrap::PrePostProcessorWrap(const Napi::CallbackInfo& info)
    : Napi::ObjectWrap<PrePostProcessorWrap>(info),
      _ppp(nullptr) {
    try {
        OPENVINO_ASSERT(info.Length() == 1, "Invalid number of arguments for PrePostProcessor constructor.");
        OPENVINO_ASSERT(ov::js::validate_value<ModelWrap>(info.Env(), info[0]),
                        "PrePostProcessor constructor expects a Model object.");
        auto m = Napi::ObjectWrap<ModelWrap>::Unwrap(info[0].ToObject());
        _ppp = std::make_unique<ov::preprocess::PrePostProcessor>(m->get_model());
    } catch (const std::exception& e) {
        reportError(info.Env(), e.what());
    }
}

Napi::Function PrePostProcessorWrap::get_class(Napi::Env env) {
    return DefineClass(env,
                       "PrePostProcessorWrap",
                       {InstanceMethod("input", &PrePostProcessorWrap::input),
                        InstanceMethod("output", &PrePostProcessorWrap::output),
                        InstanceMethod("build", &PrePostProcessorWrap::build)});
}

Napi::Value PrePostProcessorWrap::input(const Napi::CallbackInfo& info) {
    if (info.Length() != 0 && info.Length() != 1) {
        reportError(info.Env(), "Wrong number of parameters.");
        return info.Env().Undefined();
    }
    try {
        Napi::Object obj = InputInfo::get_class_constructor(info.Env()).New({});
        auto input_info = Napi::ObjectWrap<InputInfo>::Unwrap(obj);
        if (info.Length() == 0) {
            input_info->set_input_info(_ppp->input());
        } else if (info[0].IsNumber()) {
            input_info->set_input_info(_ppp->input(js_to_cpp<size_t>(info.Env(), info[0])));
        } else if (info[0].IsString()) {
            input_info->set_input_info(_ppp->input(info[0].ToString().Utf8Value()));
        } else {
            reportError(info.Env(), "Invalid parameter.");
            return info.Env().Undefined();
        }
        return obj;
    } catch (const std::exception& e) {
        reportError(info.Env(), e.what());
        return info.Env().Undefined();
    }
}

Napi::Value PrePostProcessorWrap::output(const Napi::CallbackInfo& info) {
    if (info.Length() != 0 && info.Length() != 1) {
        reportError(info.Env(), "Wrong number of parameters.");
        return info.Env().Undefined();
    }
    try {
        Napi::Object obj = OutputInfo::get_class_constructor(info.Env()).New({});
        auto output_info = Napi::ObjectWrap<OutputInfo>::Unwrap(obj);
        if (info.Length() == 0) {
            output_info->set_output_info(_ppp->output());
        } else if (info[0].IsNumber()) {
            output_info->set_output_info(_ppp->output(js_to_cpp<size_t>(info.Env(), info[0])));
        } else if (info[0].IsString()) {
            output_info->set_output_info(_ppp->output(info[0].ToString().Utf8Value()));
        } else {
            reportError(info.Env(), "Invalid parameter.");
            return info.Env().Undefined();
        }
        return obj;
    } catch (const std::exception& e) {
        reportError(info.Env(), e.what());
        return info.Env().Undefined();
    }
}

void PrePostProcessorWrap::build(const Napi::CallbackInfo& info) {
    try {
        _ppp->build();
    } catch (const std::exception& e) {
        reportError(info.Env(), e.what());
    }
}
