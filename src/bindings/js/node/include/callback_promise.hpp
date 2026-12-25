// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <napi.h>

#include <concepts>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>

#include "node/include/helper.hpp"
#include "openvino/core/except.hpp"

using CompletionCallback = std::function<void(std::exception_ptr)>;

/** start(done) runs on the JS thread and either throws or arranges exactly one call to done
 *  (nullptr on success, an exception on failure). On success, collect_result() snapshots the
 *  result in the native callback without using JS; to_js(env) converts it on the JS thread. */
template <typename Operation>
concept CallbackOperation = std::is_object_v<Operation> && std::move_constructible<Operation> &&
                            requires(Operation & operation, CompletionCallback done, Napi::Env env) {
    { operation.start(std::move(done)) } -> std::same_as<void>;
    { operation.collect_result() } -> std::same_as<void>;
    { operation.to_js(env) } -> std::convertible_to<Napi::Value>;
};

/**
 * @brief Connects one native callback-based operation to a JavaScript promise.
 * Owns the operation across the native callback and JS delivery. After setup, the
 * thread-safe function's finalizer owns cleanup, even if Worker shutdown prevents delivery.
 */
template <CallbackOperation Operation>
struct PendingCallback {
    explicit PendingCallback(Operation operation) : operation(std::move(operation)) {}

    /** Start on the JS thread. If setup or launch throws, the caller must reject its deferred;
     *  after a successful launch, the native callback schedules delivery instead. */
    static void start(Napi::Env env, const char* resource_name, Napi::Promise::Deferred deferred, Operation operation) {
        auto state = std::make_unique<PendingCallback>(std::move(operation));
        const auto guard = state->completion_guard;
        const auto completion_tsfn = state->make_completion_tsfn(env, resource_name, deferred);
        auto* pending = state.release();
        guard->pending = pending;
        try {
            CompletionCallback done = [guard, completion_tsfn](std::exception_ptr error) {
                guard->finish(error, completion_tsfn);
            };
            pending->operation.start(std::move(done));
        } catch (...) {
            if (guard->detach()) {
                completion_tsfn.Release();
            }
            throw;
        }
    }

private:
    /**
     * The native callback may outlive PendingCallback during Worker shutdown. It keeps this guard
     * alive, not the operation: the Node finalizer detaches the non-owning pointer before deletion.
     */
    struct CompletionGuard {
        std::mutex mutex;
        PendingCallback* pending = nullptr;

        /**
         * Record the result or error and queue delivery to JS at most once. Keep the mutex locked
         * through the last use of the thread-safe function so finalization cannot race with it.
         */
        void finish(std::exception_ptr error, const Napi::ThreadSafeFunction& completion_tsfn) {
            std::lock_guard lock(mutex);
            auto* state = std::exchange(pending, nullptr);
            if (!state) {
                return;
            }
            if (!error) {
                try {
                    state->operation.collect_result();
                } catch (...) {
                    error = std::current_exception();
                }
            }
            state->native_error = std::move(error);
            release_tsfn_after_blocking_call(completion_tsfn, completion_tsfn.BlockingCall());
        }

        /**
         * Make later finish() calls no-ops. If finish() already holds the mutex, wait for it to finish.
         * @return true if this call cleared a pending operation. On start failure, the caller must
         * then release the thread-safe function itself.
         */
        bool detach() {
            std::lock_guard lock(mutex);
            return std::exchange(pending, nullptr) != nullptr;
        }
    };

    /** Detach the native callback before destroying the state, even if JS delivery never ran. */
    static void finalize(napi_env, void* data, void*) {
        std::unique_ptr<PendingCallback> state(static_cast<PendingCallback*>(data));
        state->completion_guard->detach();
    }

    /** Register JS delivery and finalization with Node-API; resource_name identifies the operation in async hooks. */
    Napi::ThreadSafeFunction make_completion_tsfn(Napi::Env env,
                                             const char* resource_name,
                                             Napi::Promise::Deferred deferred) {
        auto on_complete = Napi::Function::New(env, [this, deferred](const Napi::CallbackInfo& info) {
            if (native_error) {
                reject_promise(info.Env(), deferred, native_error);
                return;
            }
            try {
                deferred.Resolve(operation.to_js(info.Env()));
            } catch (...) {
                reject_promise(info.Env(), deferred, std::current_exception());
            }
        });
        const auto name = Napi::String::New(env, resource_name);
        napi_threadsafe_function handle;
        const auto status = napi_create_threadsafe_function(env,
                                                            on_complete,
                                                            nullptr,
                                                            name,
                                                            0,
                                                            1,
                                                            this,
                                                            finalize,
                                                            nullptr,
                                                            nullptr,
                                                            &handle);
        OPENVINO_ASSERT(status == napi_ok, "Failed to create thread-safe function '", resource_name, "' (napi_status=", status, ").");
        return Napi::ThreadSafeFunction(handle);
    }

    Operation operation;
    std::shared_ptr<CompletionGuard> completion_guard = std::make_shared<CompletionGuard>();
    std::exception_ptr native_error;
};