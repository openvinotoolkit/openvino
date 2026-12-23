// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <memory>

#include "openvino/openvino.hpp"
#include "openvino/opsets/opset13.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/threading/executor_manager.hpp"

TEST(CPUExclusiveQueueLifecycle, UnloadLastPluginOnly) {
    auto manager = ov::threading::executor_manager();
    const auto before = manager->get_executors_number();
    auto input = std::make_shared<ov::opset13::Parameter>(ov::element::f32, ov::Shape{1, 4});
    auto model = std::make_shared<ov::Model>(
        ov::OutputVector{std::make_shared<ov::opset13::Relu>(input)}, ov::ParameterVector{input});

    ov::Core first_core;
    ov::Core second_core;
    auto first_model = first_core.compile_model(model, "CPU", ov::internal::exclusive_async_requests(true));
    auto second_model = second_core.compile_model(model, "CPU", ov::internal::exclusive_async_requests(true));
    ASSERT_EQ(manager->get_executors_number(), before + 1);
    std::weak_ptr<ov::threading::ITaskExecutor> queue = manager->get_executor("CPUExclusiveQueue");

    first_model = {};
    first_core.unload_plugin("CPU");
    ASSERT_EQ(manager->get_executors_number(), before + 1);
    ASSERT_FALSE(queue.expired());

    ov::Core third_core;
    auto third_model = third_core.compile_model(model, "CPU", ov::internal::exclusive_async_requests(true));
    EXPECT_EQ(manager->get_executor("CPUExclusiveQueue"), queue.lock());

    second_model = {};
    second_core.unload_plugin("CPU");
    ASSERT_EQ(manager->get_executors_number(), before + 1);
    third_model = {};
    third_core.unload_plugin("CPU");
    EXPECT_EQ(manager->get_executors_number(), before);
    EXPECT_TRUE(queue.expired());
}

TEST(CPUExclusiveQueueLifecycle, NonExclusivePluginDoesNotRetainQueue) {
    auto manager = ov::threading::executor_manager();
    const auto before = manager->get_executors_number();
    auto input = std::make_shared<ov::opset13::Parameter>(ov::element::f32, ov::Shape{1, 4});
    auto model = std::make_shared<ov::Model>(
        ov::OutputVector{std::make_shared<ov::opset13::Relu>(input)}, ov::ParameterVector{input});
    ov::Core exclusive_core;
    ov::Core normal_core;
    auto exclusive = exclusive_core.compile_model(model, "CPU", ov::internal::exclusive_async_requests(true));
    auto normal = normal_core.compile_model(model, "CPU", ov::internal::exclusive_async_requests(false));
    std::weak_ptr<ov::threading::ITaskExecutor> queue = manager->get_executor("CPUExclusiveQueue");
    exclusive = {};
    exclusive_core.unload_plugin("CPU");
    EXPECT_EQ(manager->get_executors_number(), before);
    EXPECT_TRUE(queue.expired());
    normal = {};
    normal_core.unload_plugin("CPU");
}
