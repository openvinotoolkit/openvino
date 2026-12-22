// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov::test {

// --- ov::hint::num_requests (uint32_t property) ---

// Negative values from different signed types should be rejected
TEST(PropertyValidation, NumRequestsRejectsNegativeInt) {
    OV_EXPECT_THROW(std::ignore = ov::hint::num_requests(-1), ov::Exception, testing::HasSubstr("negative"));
    OV_EXPECT_THROW(std::ignore = ov::hint::num_requests(-100), ov::Exception, testing::HasSubstr("negative"));
    OV_EXPECT_THROW(std::ignore = ov::hint::num_requests(std::numeric_limits<int>::min()),
                    ov::Exception,
                    testing::HasSubstr("negative"));
}

TEST(PropertyValidation, NumRequestsRejectsNegativeLong) {
    OV_EXPECT_THROW(std::ignore = ov::hint::num_requests(-1L), ov::Exception, testing::HasSubstr("negative"));
    OV_EXPECT_THROW(std::ignore = ov::hint::num_requests(static_cast<long>(-100)),
                    ov::Exception,
                    testing::HasSubstr("negative"));
    OV_EXPECT_THROW(std::ignore = ov::hint::num_requests(std::numeric_limits<long>::min()),
                    ov::Exception,
                    testing::HasSubstr("negative"));
}

TEST(PropertyValidation, NumRequestsRejectsNegativeInt64) {
    OV_EXPECT_THROW(std::ignore = ov::hint::num_requests(int64_t{-1}), ov::Exception, testing::HasSubstr("negative"));
    OV_EXPECT_THROW(std::ignore = ov::hint::num_requests(std::numeric_limits<int64_t>::min()),
                    ov::Exception,
                    testing::HasSubstr("negative"));
}

TEST(PropertyValidation, NumRequestsRejectsNegativeShort) {
    OV_EXPECT_THROW(std::ignore = ov::hint::num_requests(short{-1}), ov::Exception, testing::HasSubstr("negative"));
    OV_EXPECT_THROW(std::ignore = ov::hint::num_requests(std::numeric_limits<short>::min()),
                    ov::Exception,
                    testing::HasSubstr("negative"));
}

TEST(PropertyValidation, NumRequestsRejectsNegativeSignedChar) {
    OV_EXPECT_THROW(std::ignore = ov::hint::num_requests(static_cast<signed char>(-1)),
                    ov::Exception,
                    testing::HasSubstr("negative"));
    OV_EXPECT_THROW(std::ignore = ov::hint::num_requests(std::numeric_limits<signed char>::min()),
                    ov::Exception,
                    testing::HasSubstr("negative"));
}

// Zero from signed types should be accepted
TEST(PropertyValidation, NumRequestsAcceptsZeroFromSignedTypes) {
    OV_ASSERT_NO_THROW({
        auto kv = ov::hint::num_requests(0);
        EXPECT_EQ(kv.second.as<uint32_t>(), 0u);
    });
    OV_ASSERT_NO_THROW({
        auto kv = ov::hint::num_requests(0L);
        EXPECT_EQ(kv.second.as<uint32_t>(), 0u);
    });
    OV_ASSERT_NO_THROW({
        auto kv = ov::hint::num_requests(int64_t{0});
        EXPECT_EQ(kv.second.as<uint32_t>(), 0u);
    });
    OV_ASSERT_NO_THROW({
        auto kv = ov::hint::num_requests(short{0});
        EXPECT_EQ(kv.second.as<uint32_t>(), 0u);
    });
}

// Positive values from signed types should be accepted
TEST(PropertyValidation, NumRequestsAcceptsPositiveFromSignedTypes) {
    OV_ASSERT_NO_THROW({
        auto kv = ov::hint::num_requests(1);
        EXPECT_EQ(kv.second.as<uint32_t>(), 1u);
    });
    OV_ASSERT_NO_THROW({
        auto kv = ov::hint::num_requests(100);
        EXPECT_EQ(kv.second.as<uint32_t>(), 100u);
    });
    OV_ASSERT_NO_THROW({
        auto kv = ov::hint::num_requests(std::numeric_limits<int>::max());
        EXPECT_EQ(kv.second.as<uint32_t>(), static_cast<uint32_t>(std::numeric_limits<int>::max()));
    });
}

// Unsigned types should always be accepted
TEST(PropertyValidation, NumRequestsAcceptsUnsignedTypes) {
    OV_ASSERT_NO_THROW({
        auto kv = ov::hint::num_requests(uint32_t{0});
        EXPECT_EQ(kv.second.as<uint32_t>(), 0u);
    });
    OV_ASSERT_NO_THROW({
        auto kv = ov::hint::num_requests(uint32_t{100});
        EXPECT_EQ(kv.second.as<uint32_t>(), 100u);
    });
    OV_ASSERT_NO_THROW({
        auto kv = ov::hint::num_requests(std::numeric_limits<uint32_t>::max());
        EXPECT_EQ(kv.second.as<uint32_t>(), std::numeric_limits<uint32_t>::max());
    });
}

// --- ov::auto_batch_timeout (uint32_t property) ---

TEST(PropertyValidation, AutoBatchTimeoutRejectsNegativeInt) {
    OV_EXPECT_THROW(std::ignore = ov::auto_batch_timeout(-1), ov::Exception, testing::HasSubstr("negative"));
    OV_EXPECT_THROW(std::ignore = ov::auto_batch_timeout(-1000), ov::Exception, testing::HasSubstr("negative"));
    OV_EXPECT_THROW(std::ignore = ov::auto_batch_timeout(std::numeric_limits<int>::min()),
                    ov::Exception,
                    testing::HasSubstr("negative"));
}

TEST(PropertyValidation, AutoBatchTimeoutAcceptsZeroAndPositive) {
    OV_ASSERT_NO_THROW({
        auto kv = ov::auto_batch_timeout(0);
        EXPECT_EQ(kv.second.as<uint32_t>(), 0u);
    });
    OV_ASSERT_NO_THROW({
        auto kv = ov::auto_batch_timeout(1000);
        EXPECT_EQ(kv.second.as<uint32_t>(), 1000u);
    });
    OV_ASSERT_NO_THROW({
        auto kv = ov::auto_batch_timeout(uint32_t{5000});
        EXPECT_EQ(kv.second.as<uint32_t>(), 5000u);
    });
}

// --- ov::hint::dynamic_quantization_group_size (uint64_t property) ---

TEST(PropertyValidation, DynamicQuantizationGroupSizeRejectsNegativeInt) {
    OV_EXPECT_THROW(std::ignore = ov::hint::dynamic_quantization_group_size(-1),
                    ov::Exception,
                    testing::HasSubstr("negative"));
    OV_EXPECT_THROW(std::ignore = ov::hint::dynamic_quantization_group_size(int64_t{-1}),
                    ov::Exception,
                    testing::HasSubstr("negative"));
    OV_EXPECT_THROW(std::ignore = ov::hint::dynamic_quantization_group_size(std::numeric_limits<int64_t>::min()),
                    ov::Exception,
                    testing::HasSubstr("negative"));
}

TEST(PropertyValidation, DynamicQuantizationGroupSizeAcceptsZeroAndPositive) {
    OV_ASSERT_NO_THROW({
        auto kv = ov::hint::dynamic_quantization_group_size(0);
        EXPECT_EQ(kv.second.as<uint64_t>(), 0u);
    });
    OV_ASSERT_NO_THROW({
        auto kv = ov::hint::dynamic_quantization_group_size(128);
        EXPECT_EQ(kv.second.as<uint64_t>(), 128u);
    });
    OV_ASSERT_NO_THROW({
        auto kv = ov::hint::dynamic_quantization_group_size(uint64_t{256});
        EXPECT_EQ(kv.second.as<uint64_t>(), 256u);
    });
}

// --- ov::key_cache_group_size (uint64_t property) ---

TEST(PropertyValidation, KeyCacheGroupSizeRejectsNegativeInt) {
    OV_EXPECT_THROW(std::ignore = ov::key_cache_group_size(-1), ov::Exception, testing::HasSubstr("negative"));
    OV_EXPECT_THROW(std::ignore = ov::key_cache_group_size(int64_t{-100}),
                    ov::Exception,
                    testing::HasSubstr("negative"));
    OV_EXPECT_THROW(std::ignore = ov::key_cache_group_size(std::numeric_limits<int>::min()),
                    ov::Exception,
                    testing::HasSubstr("negative"));
}

TEST(PropertyValidation, KeyCacheGroupSizeAcceptsZeroAndPositive) {
    OV_ASSERT_NO_THROW({
        auto kv = ov::key_cache_group_size(0);
        EXPECT_EQ(kv.second.as<uint64_t>(), 0u);
    });
    OV_ASSERT_NO_THROW({
        auto kv = ov::key_cache_group_size(64);
        EXPECT_EQ(kv.second.as<uint64_t>(), 64u);
    });
}

// --- ov::value_cache_group_size (uint64_t property) ---

TEST(PropertyValidation, ValueCacheGroupSizeRejectsNegativeInt) {
    OV_EXPECT_THROW(std::ignore = ov::value_cache_group_size(-1), ov::Exception, testing::HasSubstr("negative"));
    OV_EXPECT_THROW(std::ignore = ov::value_cache_group_size(int64_t{-1}),
                    ov::Exception,
                    testing::HasSubstr("negative"));
}

TEST(PropertyValidation, ValueCacheGroupSizeAcceptsZeroAndPositive) {
    OV_ASSERT_NO_THROW({
        auto kv = ov::value_cache_group_size(0);
        EXPECT_EQ(kv.second.as<uint64_t>(), 0u);
    });
    OV_ASSERT_NO_THROW({
        auto kv = ov::value_cache_group_size(uint64_t{128});
        EXPECT_EQ(kv.second.as<uint64_t>(), 128u);
    });
}

// --- Signed properties: verify they still accept negative values ---

TEST(PropertyValidation, InferenceNumThreadsAcceptsNegative) {
    // int32_t property - negative values are valid
    OV_ASSERT_NO_THROW({
        auto kv = ov::inference_num_threads(-1);
        EXPECT_EQ(kv.second.as<int32_t>(), -1);
    });
    OV_ASSERT_NO_THROW({
        auto kv = ov::inference_num_threads(std::numeric_limits<int32_t>::min());
        EXPECT_EQ(kv.second.as<int32_t>(), std::numeric_limits<int32_t>::min());
    });
}

TEST(PropertyValidation, CompilationNumThreadsAcceptsNegative) {
    // int32_t property - negative values are valid
    OV_ASSERT_NO_THROW({
        auto kv = ov::compilation_num_threads(-1);
        EXPECT_EQ(kv.second.as<int32_t>(), -1);
    });
}

// --- Overflow tests: values exceeding uint32_t max from int64_t ---

TEST(PropertyValidation, NumRequestsRejectsOverflowFromInt64) {
    // int64_t value larger than uint32_t max should be rejected
    int64_t overflow_value = static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1;
    OV_EXPECT_THROW(std::ignore = ov::hint::num_requests(overflow_value), ov::Exception, testing::HasSubstr("exceeds"));
}

TEST(PropertyValidation, NumRequestsAcceptsMaxUint32FromInt64) {
    // int64_t value equal to uint32_t max should be accepted
    int64_t max_value = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
    OV_ASSERT_NO_THROW({
        auto kv = ov::hint::num_requests(max_value);
        EXPECT_EQ(kv.second.as<uint32_t>(), std::numeric_limits<uint32_t>::max());
    });
}

TEST(PropertyValidation, AutoBatchTimeoutRejectsOverflowFromInt64) {
    int64_t overflow_value = static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1;
    OV_EXPECT_THROW(std::ignore = ov::auto_batch_timeout(overflow_value), ov::Exception, testing::HasSubstr("exceeds"));
}

// uint32_t properties: string "-1" should be rejected
TEST(PropertyValidation, NumRequestsRejectsNegativeString) {
    // String "-1" should behave the same as int -1
    OV_EXPECT_THROW(std::ignore = ov::hint::num_requests("-1"), ov::Exception, testing::HasSubstr("negative"));
    OV_EXPECT_THROW(std::ignore = ov::hint::num_requests(std::string{"-1"}),
                    ov::Exception,
                    testing::HasSubstr("negative"));
    OV_EXPECT_THROW(std::ignore = ov::hint::num_requests("-100"), ov::Exception, testing::HasSubstr("negative"));
}

TEST(PropertyValidation, AutoBatchTimeoutRejectsNegativeString) {
    OV_EXPECT_THROW(std::ignore = ov::auto_batch_timeout("-1"), ov::Exception, testing::HasSubstr("negative"));
    OV_EXPECT_THROW(std::ignore = ov::auto_batch_timeout(std::string{"-500"}),
                    ov::Exception,
                    testing::HasSubstr("negative"));
}

// String edge case
TEST(PropertyValidation, NumRequestsRejectsNegativeStringWithWhitespace) {
    // " -1" with leading whitespace should be rejected
    OV_EXPECT_THROW(std::ignore = ov::hint::num_requests(" -1"), ov::Exception, testing::HasSubstr("negative"));
}

// Positive string values should be accepted
TEST(PropertyValidation, NumRequestsAcceptsPositiveString) {
    OV_ASSERT_NO_THROW({
        auto kv = ov::hint::num_requests("0");
        EXPECT_EQ(kv.second.as<uint32_t>(), 0u);
    });
    OV_ASSERT_NO_THROW({
        auto kv = ov::hint::num_requests("42");
        EXPECT_EQ(kv.second.as<uint32_t>(), 42u);
    });
    OV_ASSERT_NO_THROW({
        auto kv = ov::hint::num_requests(std::string{"100"});
        EXPECT_EQ(kv.second.as<uint32_t>(), 100u);
    });
}

TEST(PropertyValidation, AutoBatchTimeoutAcceptsPositiveString) {
    OV_ASSERT_NO_THROW({
        auto kv = ov::auto_batch_timeout("0");
        EXPECT_EQ(kv.second.as<uint32_t>(), 0u);
    });
    OV_ASSERT_NO_THROW({
        auto kv = ov::auto_batch_timeout("1000");
        EXPECT_EQ(kv.second.as<uint32_t>(), 1000u);
    });
}

TEST(PropertiesValidation, BoolPropertyAcceptsIntegerValues) {
    OV_ASSERT_NO_THROW(std::ignore = ov::enable_mmap(true));
    OV_ASSERT_NO_THROW(std::ignore = ov::enable_mmap(1));
    OV_ASSERT_NO_THROW(std::ignore = ov::enable_mmap(2));
    OV_ASSERT_NO_THROW(std::ignore = ov::enable_mmap(0));
}

// --- ov::weights_handle_provider (write-only callback property) ---

TEST(PropertyWeightsHandleProvider, NameTypeAndMutability) {
    EXPECT_EQ(std::string(ov::weights_handle_provider.name()), "WEIGHTS_HANDLE_PROVIDER");
    static_assert(ov::weights_handle_provider.mutability == ov::PropertyMutability::WO);
    static_assert(std::is_same_v<decltype(ov::weights_handle_provider)::value_type, ov::FileHandleProvider>);
}

TEST(PropertyWeightsHandleProvider, KeepsCallableValue) {
    const auto [name, value] = ov::weights_handle_provider([] {
        return ov::FileHandle{};
    });
    EXPECT_EQ(name, ov::weights_handle_provider.name());
    ASSERT_TRUE(value.is<ov::FileHandleProvider>());
    EXPECT_EQ(value.as<ov::FileHandleProvider>()(), ov::FileHandle{});
}

// --- ov::QoS / ov::qos (write-only enum property) ---

TEST(PropertyQoS, NameAndMutability) {
    EXPECT_EQ(std::string(ov::qos.name()), "QOS");
    static_assert(ov::qos.mutability == ov::PropertyMutability::WO);
}

TEST(PropertyQoS, PrintAndParseAllLevels) {
    const std::vector<std::pair<ov::QoS, std::string>> levels = {{ov::QoS::DEFAULT, "DEFAULT"},
                                                                 {ov::QoS::HIGH, "HIGH"},
                                                                 {ov::QoS::MEDIUM, "MEDIUM"},
                                                                 {ov::QoS::LOW, "LOW"},
                                                                 {ov::QoS::UTILITY, "UTILITY"},
                                                                 {ov::QoS::ECO, "ECO"}};
    for (const auto& [level, name] : levels) {
        std::stringstream out;
        out << level;
        EXPECT_EQ(out.str(), name);

        std::stringstream in(name);
        ov::QoS parsed = ov::QoS::DEFAULT;
        in >> parsed;
        EXPECT_EQ(parsed, level);
    }
}

TEST(PropertyQoS, ParseIsCaseInsensitive) {
    EXPECT_EQ(ov::Any("eco").as<ov::QoS>(), ov::QoS::ECO);
    EXPECT_EQ(ov::Any("Utility").as<ov::QoS>(), ov::QoS::UTILITY);
}

TEST(PropertyQoS, ParseRejectsUnknownLevel) {
    OV_EXPECT_THROW(std::ignore = ov::Any("ultra").as<ov::QoS>(),
                    ov::Exception,
                    testing::HasSubstr("Unsupported QoS level"));
}

TEST(PropertyQoS, PropertyHoldsValue) {
    auto kv = ov::qos(ov::QoS::LOW);
    EXPECT_EQ(kv.first, "QOS");
    EXPECT_EQ(kv.second.as<ov::QoS>(), ov::QoS::LOW);
    EXPECT_EQ(kv.second.as<std::string>(), "LOW");
}

// --- ov::QoSInfo / ov::qos_info (read-only struct property) ---

TEST(PropertyQoSInfo, NameAndMutability) {
    EXPECT_EQ(std::string(ov::qos_info.name()), "QOS_INFO");
    static_assert(ov::qos_info.mutability == ov::PropertyMutability::RO);
}

TEST(PropertyQoSInfo, DefaultConstructedAtCompileTime) {
    constexpr ov::QoSInfo info{};
    static_assert(info.level == ov::QoS::DEFAULT);
    static_assert(!info.is_overridden);
}

TEST(PropertyQoSInfo, Print) {
    std::stringstream out;
    out << ov::QoSInfo{ov::QoS::LOW, true};
    EXPECT_EQ(out.str(), "{level: LOW is_overridden: 1}");
}

TEST(PropertyQoSInfo, PrintAndParseRoundTrip) {
    for (const auto& expected : {ov::QoSInfo{ov::QoS::ECO, true}, ov::QoSInfo{ov::QoS::MEDIUM, false}}) {
        const auto parsed = ov::Any(ov::Any(expected).as<std::string>()).as<ov::QoSInfo>();
        EXPECT_EQ(parsed.level, expected.level);
        EXPECT_EQ(parsed.is_overridden, expected.is_overridden);
    }
}

TEST(PropertyQoSInfo, ParseRejectsInvalidFormat) {
    OV_EXPECT_THROW(std::ignore = ov::Any("{level: LOW is_overridden: maybe}").as<ov::QoSInfo>(),
                    ov::Exception,
                    testing::HasSubstr("Could not deserialize QoSInfo"));
}

}  // namespace ov::test
