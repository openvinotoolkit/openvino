// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "cache_controller.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/mp/collective_contract.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_icompiled_model.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_iplugin.hpp"

namespace ov::mp {
namespace {

using ::testing::HasSubstr;
using Group = ov::AttentionCache::GroupInfo;

/// A KEY_VALUE group of one tensor.
Group key_value(const ov::PartialShape& shape, size_t block_size = 16, const std::string& name = "key_cache.0") {
    Group group;
    group.kind = Group::Kind::KEY_VALUE;
    group.tensors = {{name, 0, ov::element::f16, shape}};
    group.block_size = block_size;
    return group;
}

/// A rank model with the input "key_cache.0", reporting `groups` as its caches.
ov::SoPtr<ov::ICompiledModel> rank_model(const std::vector<Group>& groups) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape::dynamic());
    input->output(0).set_names({"key_cache.0"});
    auto compiled =
        std::make_shared<::testing::NiceMock<ov::MockICompiledModel>>(nullptr, std::make_shared<ov::MockIPlugin>());
    ON_CALL(*compiled, inputs())
        .WillByDefault(::testing::ReturnRefOfCopy(std::vector<ov::Output<const ov::Node>>{input->output(0)}));
    ON_CALL(*compiled, get_property(ov::mp::internal::cache_groups.name()))
        .WillByDefault(::testing::Return(ov::Any(groups)));
    return {compiled, nullptr};
}

/// The controller of two ranks on GPU.0 and GPU.1 reporting `first` and `second`.
std::shared_ptr<CacheController> create(const std::vector<Group>& first, const std::vector<Group>& second) {
    return CacheController::create({rank_model(first), rank_model(second)}, {"GPU.0", "GPU.1"}, nullptr, 1);
}

// What the rank devices report has to be one KV cache they lay out alike, its blocks of a known size and its
// tensors inputs of the rank models.
TEST(MPCacheControllerTest, RejectsCachesItCannotSplitAcrossTheRanks) {
    const ov::PartialShape shape{-1, 4, 16, 64};
    auto state = key_value(shape);
    state.kind = Group::Kind::LINEAR_ATTENTION_STATE;
    OV_EXPECT_THROW(create({state}, {state}), ov::Exception, HasSubstr("GPU.0 reports other caches"));
    OV_EXPECT_THROW(create({key_value(shape)}, {key_value(shape, 32)}),
                    ov::Exception,
                    HasSubstr("The rank devices lay out the paged-attention cache differently"));
    const ov::PartialShape unsized{-1, 4, -1, 64};
    OV_EXPECT_THROW(create({key_value(unsized)}, {key_value(unsized)}),
                    ov::Exception,
                    HasSubstr("GPU.0 reports the cache tensor 'key_cache.0' without the size of a block"));
    OV_EXPECT_THROW(create({key_value(shape, 16, "value_cache.0")}, {key_value(shape, 16, "value_cache.0")}),
                    ov::Exception,
                    HasSubstr("reports the cache tensor 'value_cache.0', which is none of its inputs"));
}

}  // namespace
}  // namespace ov::mp
