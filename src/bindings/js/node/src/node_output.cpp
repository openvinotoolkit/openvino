// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "node/include/node_output.hpp"

#include "node/include/addon.hpp"
#include "node/include/errors.hpp"
#include "node/include/helper.hpp"
#include "node/include/partial_shape_wrap.hpp"

Output<ov::Node>::Output(const Napi::CallbackInfo& info) : Napi::ObjectWrap<Output<ov::Node>>(info), _output{} {}

Napi::Function Output<ov::Node>::get_class(Napi::Env env) {
    return Output::DefineClass(
        env,
        "Output",
        {Output<ov::Node>::InstanceMethod("getShape", &Output<ov::Node>::get_shape),
         Output<ov::Node>::InstanceAccessor("shape", &Output<ov::Node>::get_shape, nullptr),
         Output<ov::Node>::InstanceMethod("getPartialShape", &Output<ov::Node>::get_partial_shape),
         Output<ov::Node>::InstanceMethod("getAnyName", &Output<ov::Node>::get_any_name),
         Output<ov::Node>::InstanceMethod("setNames", &Output<ov::Node>::set_names),
         Output<ov::Node>::InstanceAccessor("anyName", &Output<ov::Node>::get_any_name, nullptr),
         Output<ov::Node>::InstanceMethod("toString", &Output<ov::Node>::get_any_name)});
}

ov::Output<ov::Node> Output<ov::Node>::get_output() const {
    return _output;
}

Napi::Object Output<ov::Node>::wrap(Napi::Env env, ov::Output<ov::Node> output) {
    const auto& prototype = env.GetInstanceData<AddonData>()->output;
    if (!prototype) {
        OPENVINO_THROW("Invalid pointer to Output prototype.");
    }
    const auto& obj = prototype.New({});
    Output* output_ptr = Napi::ObjectWrap<Output>::Unwrap(obj);
    output_ptr->_output = output;
    return obj;
}

Napi::Value Output<ov::Node>::get_shape(const Napi::CallbackInfo& info) {
    try {
        return cpp_to_js<ov::Shape, Napi::Array>(info, _output.get_shape());
    } catch (const std::exception& e) {
        reportError(info.Env(), e.what());
        return info.Env().Undefined();
    }
}

Napi::Value Output<ov::Node>::get_partial_shape(const Napi::CallbackInfo& info) {
    try {
        return PartialShapeWrap::wrap(info.Env(), _output.get_partial_shape());
    } catch (const std::exception& e) {
        reportError(info.Env(), e.what());
        return info.Env().Undefined();
    }
}

Napi::Value Output<ov::Node>::get_any_name(const Napi::CallbackInfo& info) {
    try {
        return Napi::String::New(info.Env(), _output.get_any_name());
    } catch (const std::exception& e) {
        reportError(info.Env(), e.what());
        return info.Env().Undefined();
    }
}

Napi::Value Output<ov::Node>::set_names(const Napi::CallbackInfo& info) {
    try {
        OPENVINO_ASSERT(info.Length() == 1, "setNames() expects exactly one array argument.");
        OPENVINO_ASSERT(_output.get_node(), "setNames() called on an uninitialized Output.");
        _output.set_names(js_to_cpp<std::unordered_set<std::string>>(info, 0));
    } catch (const std::exception& e) {
        reportError(info.Env(), e.what());
    }
    return info.Env().Undefined();
}

Output<const ov::Node>::Output(const Napi::CallbackInfo& info)
    : Napi::ObjectWrap<Output<const ov::Node>>(info),
      _output{} {}

Napi::Function Output<const ov::Node>::get_class(Napi::Env env) {
    return Output::DefineClass(
        env,
        "ConstOutput",
        {Output<const ov::Node>::InstanceMethod("getShape", &Output<const ov::Node>::get_shape),
         Output<const ov::Node>::InstanceAccessor("shape", &Output<const ov::Node>::get_shape, nullptr),
         Output<const ov::Node>::InstanceMethod("getPartialShape", &Output<const ov::Node>::get_partial_shape),
         Output<const ov::Node>::InstanceMethod("getAnyName", &Output<const ov::Node>::get_any_name),
         Output<const ov::Node>::InstanceAccessor("anyName", &Output<const ov::Node>::get_any_name, nullptr),
         Output<const ov::Node>::InstanceMethod("toString", &Output<const ov::Node>::get_any_name)});
}

ov::Output<const ov::Node> Output<const ov::Node>::get_output() const {
    return _output;
}

Napi::Object Output<const ov::Node>::wrap(Napi::Env env, ov::Output<const ov::Node> output) {
    const auto& prototype = env.GetInstanceData<AddonData>()->const_output;
    if (!prototype) {
        OPENVINO_THROW("Invalid pointer to ConstOutput prototype.");
    }
    const auto& obj = prototype.New({});
    Output* output_ptr = Napi::ObjectWrap<Output>::Unwrap(obj);
    output_ptr->_output = output;
    return obj;
}

Napi::Value Output<const ov::Node>::get_shape(const Napi::CallbackInfo& info) {
    try {
        return cpp_to_js<ov::Shape, Napi::Array>(info, _output.get_shape());
    } catch (const std::exception& e) {
        reportError(info.Env(), e.what());
        return info.Env().Undefined();
    }
}

Napi::Value Output<const ov::Node>::get_partial_shape(const Napi::CallbackInfo& info) {
    try {
        return PartialShapeWrap::wrap(info.Env(), _output.get_partial_shape());
    } catch (const std::exception& e) {
        reportError(info.Env(), e.what());
        return info.Env().Undefined();
    }
}

Napi::Value Output<const ov::Node>::get_any_name(const Napi::CallbackInfo& info) {
    try {
        return Napi::String::New(info.Env(), _output.get_any_name());
    } catch (const std::exception& e) {
        reportError(info.Env(), e.what());
        return info.Env().Undefined();
    }
}
