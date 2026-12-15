// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"

using namespace cldnn;
using namespace tests;

TEST(nvidia_onednn_runtime, default_test_engine_initializes_onednn) {
    auto engine = create_test_engine();
    ASSERT_EQ(engine->get_device_info().vendor_id, NVIDIA_VENDOR_ID);
    SKIP_IF_NOT_ONEDNN_SUPPORTED(engine->get_device_info());

    EXPECT_TRUE(onednn::is_primary_backend());
    EXPECT_FALSE(engine->get_device_info().supports_immad);
    EXPECT_EQ(get_test_default_config(*engine).get_queue_type(), QueueTypes::in_order);
#ifdef ENABLE_ONEDNN_FOR_GPU
    EXPECT_NO_THROW(engine->get_onednn_engine());
#endif
}

TEST(nvidia_onednn_runtime, explicit_test_engine_initializes_onednn) {
    auto engine = create_test_engine(get_default_engine_type(), get_default_runtime_type());
    ASSERT_EQ(engine->get_device_info().vendor_id, NVIDIA_VENDOR_ID);
    SKIP_IF_NOT_ONEDNN_SUPPORTED(engine->get_device_info());

    EXPECT_TRUE(onednn::is_primary_backend());
    EXPECT_FALSE(engine->get_device_info().supports_immad);
    EXPECT_EQ(get_test_default_config(*engine).get_queue_type(), QueueTypes::in_order);
#ifdef ENABLE_ONEDNN_FOR_GPU
    EXPECT_NO_THROW(engine->get_onednn_engine());
#endif
}
