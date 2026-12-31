// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#ifdef OV_GPU_WITH_SYCL_RT

#include "sycl_test_context.hpp"

#include "intel_gpu/runtime/device.hpp"
#include "intel_gpu/runtime/memory_caps.hpp"
#include "openvino/core/except.hpp"
#include "runtime/sycl/sycl_device_detector.hpp"
#include "runtime/sycl/sycl_device.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <regex>
#include <string>
#include <vector>

using namespace cldnn;
using namespace sycl_tests;


namespace {

struct dummy_device : public device {
public:
    dummy_device(uint32_t vendor_id, device_type type, size_t device_id) : _mem_caps({}) {
        _info = device_info{};
        _info.vendor_id = vendor_id;
        _info.dev_type = type;
        _info.device_id = static_cast<uint32_t>(device_id);
    }

    const device_info& get_info() const override { return _info; }
    memory_capabilities get_mem_caps() const override { return _mem_caps; }
    bool is_same(const device::ptr other) override {
        return this == other.get();
    }

    void initialize() override {}

    bool is_initialized() const override {
        return true;
    }

    void set_mem_caps(const memory_capabilities& memory_capabilities) override {
        _mem_caps = memory_capabilities;
    }
    ~dummy_device() = default;

private:
    device_info _info;
    memory_capabilities _mem_caps;
};

}  // namespace

TEST(sycl_devices_test, sort_order_single_vendor) {
    size_t device_id = 0;
    std::vector<device::ptr> devices_list;
    devices_list.push_back(std::make_shared<dummy_device>(INTEL_VENDOR_ID, device_type::discrete_gpu, device_id++));
    devices_list.push_back(std::make_shared<dummy_device>(INTEL_VENDOR_ID, device_type::discrete_gpu, device_id++));
    devices_list.push_back(std::make_shared<dummy_device>(INTEL_VENDOR_ID, device_type::integrated_gpu, device_id++));
    devices_list.push_back(std::make_shared<dummy_device>(INTEL_VENDOR_ID, device_type::discrete_gpu, device_id++));
    devices_list.push_back(std::make_shared<dummy_device>(INTEL_VENDOR_ID, device_type::discrete_gpu, device_id++));

    auto sorted_list = sort_devices(devices_list);

    std::vector<size_t> expected_devices_order = {2, 0, 1, 3, 4};

    std::vector<size_t> actual_devices_order;
    std::transform(sorted_list.begin(), sorted_list.end(), std::back_inserter(actual_devices_order), [](const device::ptr& d) -> size_t {
        return d->get_info().device_id;
    });

    ASSERT_EQ(expected_devices_order, actual_devices_order);
}

TEST(sycl_devices_test, sort_order_two_vendors) {
    size_t device_id = 0;
    const auto OTHER_VENDOR_ID = 0x123;
    std::vector<device::ptr> devices_list;
    devices_list.push_back(std::make_shared<dummy_device>(OTHER_VENDOR_ID, device_type::discrete_gpu, device_id++));
    devices_list.push_back(std::make_shared<dummy_device>(OTHER_VENDOR_ID, device_type::discrete_gpu, device_id++));
    devices_list.push_back(std::make_shared<dummy_device>(INTEL_VENDOR_ID, device_type::discrete_gpu, device_id++));
    devices_list.push_back(std::make_shared<dummy_device>(INTEL_VENDOR_ID, device_type::integrated_gpu, device_id++));

    auto sorted_list = sort_devices(devices_list);

    std::vector<size_t> expected_devices_order = {3, 2, 0, 1};

    std::vector<size_t> actual_devices_order;
    std::transform(sorted_list.begin(), sorted_list.end(), std::back_inserter(actual_devices_order), [](const device::ptr& d) -> size_t {
        return d->get_info().device_id;
    });

    ASSERT_EQ(expected_devices_order, actual_devices_order);
}

TEST(sycl_devices_test, sort_order_three_vendors) {
    size_t device_id = 0;
    const auto OTHER_VENDOR_ID1 = 0x123;
    const auto OTHER_VENDOR_ID2 = 0x1234;
    std::vector<device::ptr> devices_list;
    devices_list.push_back(std::make_shared<dummy_device>(OTHER_VENDOR_ID1, device_type::discrete_gpu, device_id++));
    devices_list.push_back(std::make_shared<dummy_device>(OTHER_VENDOR_ID1, device_type::discrete_gpu, device_id++));
    devices_list.push_back(std::make_shared<dummy_device>(INTEL_VENDOR_ID, device_type::integrated_gpu, device_id++));
    devices_list.push_back(std::make_shared<dummy_device>(INTEL_VENDOR_ID, device_type::discrete_gpu, device_id++));
    devices_list.push_back(std::make_shared<dummy_device>(OTHER_VENDOR_ID2, device_type::discrete_gpu, device_id++));
    devices_list.push_back(std::make_shared<dummy_device>(OTHER_VENDOR_ID2, device_type::discrete_gpu, device_id++));

    auto sorted_list = sort_devices(devices_list);

    std::vector<size_t> expected_devices_order = {2, 3, 0, 1, 4, 5};

    std::vector<size_t> actual_devices_order;
    std::transform(sorted_list.begin(), sorted_list.end(), std::back_inserter(actual_devices_order), [](const device::ptr& d) -> size_t {
        return d->get_info().device_id;
    });

    ASSERT_EQ(expected_devices_order, actual_devices_order);
}

TEST(sycl_devices_test, supported_backends_match_one_vendor) {
    using ::sycl::backend;
    using cldnn::sycl::matches_build_config;

    const bool intel_level_zero = matches_build_config(INTEL_VENDOR_ID, backend::ext_oneapi_level_zero);
    const bool intel_opencl = matches_build_config(INTEL_VENDOR_ID, backend::opencl);
    const bool nvidia_cuda = matches_build_config(NVIDIA_VENDOR_ID, backend::ext_oneapi_cuda);
    EXPECT_EQ(intel_level_zero, intel_opencl);
    EXPECT_NE(intel_level_zero, nvidia_cuda);

    EXPECT_FALSE(matches_build_config(INTEL_VENDOR_ID, backend::ext_oneapi_cuda));
    EXPECT_FALSE(matches_build_config(INTEL_VENDOR_ID, backend::ext_oneapi_hip));
    EXPECT_FALSE(matches_build_config(NVIDIA_VENDOR_ID, backend::ext_oneapi_level_zero));
    EXPECT_FALSE(matches_build_config(NVIDIA_VENDOR_ID, backend::opencl));
    EXPECT_FALSE(matches_build_config(NVIDIA_VENDOR_ID, backend::ext_oneapi_hip));
    EXPECT_FALSE(matches_build_config(0, backend::opencl));
}

TEST(sycl_devices_test, device_identity_matches_sycl_queries) {
    const std::regex bdf("([[:xdigit:]]{4}):([[:xdigit:]]{2}):([01][[:xdigit:]])\\.([0-7])");
    bool checked = false;
    for (const auto& device : ::sycl::device::get_devices(::sycl::info::device_type::gpu)) {
        if (device.get_info<::sycl::info::device::vendor_id>() != INTEL_VENDOR_ID) {
            continue;
        }
        SCOPED_TRACE(testing::Message() << device.get_backend() << ": " << device.get_info<::sycl::info::device::name>());
        std::optional<ov::device::UUID> expected_uuid;
        if (device.has(::sycl::aspect::ext_intel_device_info_uuid)) {
            const auto bytes = device.get_info<::sycl::ext::intel::info::device::uuid>();
            if (std::any_of(bytes.begin(), bytes.end(), [](uint8_t byte) {
                    return byte != 0;
                })) {
                expected_uuid = ov::device::UUID{bytes};
            }
        }
        const auto uuid = cldnn::sycl::get_device_uuid(device);
        ASSERT_EQ(uuid.has_value(), expected_uuid.has_value());
        if (expected_uuid) {
            EXPECT_EQ(uuid->uuid, expected_uuid->uuid);
        }

        checked = true;
        const auto pci = cldnn::sycl::get_pci_bus_info(device);
        if (!device.has(::sycl::aspect::ext_intel_pci_address)) {
            EXPECT_FALSE(pci.has_value());
            continue;
        }
        const auto address = device.get_info<::sycl::ext::intel::info::device::pci_address>();
        std::smatch fields;
        if (std::regex_match(address, fields, bdf)) {
            ASSERT_TRUE(pci.has_value()) << address;
            EXPECT_EQ(pci->pci_domain, std::stoul(fields[1].str(), nullptr, 16));
            EXPECT_EQ(pci->pci_bus, std::stoul(fields[2].str(), nullptr, 16));
            EXPECT_EQ(pci->pci_device, std::stoul(fields[3].str(), nullptr, 16));
            EXPECT_EQ(pci->pci_function, std::stoul(fields[4].str(), nullptr, 16));
        }
    }
    if (!checked) {
        GTEST_SKIP() << "No Intel GPU available";
    }
}

TEST(sycl_devices_test, is_same_device) {
    cldnn::sycl::sycl_device_detector device_detector;

    auto devices = device_detector.get_available_devices(nullptr, nullptr, 0, std::numeric_limits<int>::max() /* ignore sub-devices */);

    if (devices.empty())
        GTEST_SKIP() << "No available devices found";

    for (const auto& device : devices) {
        ASSERT_TRUE(device.second->is_same(device.second));
    }

    if (devices.size() > 1) {
        auto first_device = devices.begin()->second;
        auto second_device = devices.rbegin()->second;

        ASSERT_FALSE(first_device->is_same(second_device));
    }
}

// TODO: add test for on-demand initialization when it's implemented
// TEST(sycl_devices_test, on_demand_initialization)

TEST(sycl_devices_test, user_context_initialization) {
    cldnn::sycl::sycl_device_detector device_detector;
    auto devices = device_detector.get_available_devices(nullptr, nullptr, 0, -1);

    if (devices.empty())
        GTEST_SKIP() << "No available devices found";

    auto initialized_device = std::dynamic_pointer_cast<cldnn::sycl::sycl_device>(devices.begin()->second);
    ASSERT_NE(initialized_device, nullptr);
    auto user_context = initialized_device->get_context();
    auto shared_devices = device_detector.get_available_devices(&user_context, nullptr, 0, std::numeric_limits<int>::max() /* ignore sub-devices */);
    ASSERT_EQ(shared_devices.size(), 1);

    auto shared_sycl_device = std::dynamic_pointer_cast<cldnn::sycl::sycl_device>(shared_devices.begin()->second);
    ASSERT_NE(shared_sycl_device, nullptr);
    ASSERT_TRUE(shared_sycl_device->is_initialized());

    ASSERT_EQ(shared_sycl_device->get_device(), initialized_device->get_device());
    ASSERT_EQ(shared_sycl_device->get_context(), initialized_device->get_context());
    ASSERT_TRUE(initialized_device->is_same(shared_sycl_device));
}

TEST(sycl_devices_test, user_device_initialization_not_implemented) {
    cldnn::sycl::sycl_device_detector device_detector;

    auto devices = device_detector.get_available_devices(nullptr, nullptr, 0, -1);

    if (devices.empty())
        GTEST_SKIP() << "No available devices found";

    auto initialized_device = std::dynamic_pointer_cast<cldnn::sycl::sycl_device>(devices.begin()->second);
    ASSERT_NE(initialized_device, nullptr);
    auto user_device = initialized_device->get_device();

    ASSERT_ANY_THROW(device_detector.get_available_devices(nullptr, &user_device, 0, std::numeric_limits<int>::max() /* ignore sub-devices */));
}

namespace cldnn::sycl {

// Found by gtest through ADL to print the ids in the failure messages
void PrintTo(const device_candidate_id& id, std::ostream* os) {
    *os << "{platform " << id.platform_idx << ", device " << id.device_idx << "}";
}

}  // namespace cldnn::sycl

namespace {

using cldnn::sycl::device_candidate_id;
using cldnn::sycl::device_candidate_info;
using cldnn::sycl::device_identity;

// The platforms are ordered by the priority of their backends
constexpr size_t l0_platform_idx = 0;
constexpr size_t ocl_platform_idx = 1;
// A third platform exposing the same GPUs, e.g. another OpenCL implementation
constexpr size_t other_platform_idx = 2;

constexpr device_candidate_id l0(size_t device_idx) {
    return {l0_platform_idx, device_idx};
}

constexpr device_candidate_id ocl(size_t device_idx) {
    return {ocl_platform_idx, device_idx};
}

constexpr device_candidate_id other(size_t device_idx) {
    return {other_platform_idx, device_idx};
}

device_candidate_info candidate(device_candidate_id id, std::optional<ov::device::UUID> uuid, std::optional<pci_bus_info> pci_address = std::nullopt) {
    return {id, {uuid, pci_address}};
}

// A UUID ending with the given 2 bytes, the others being zero
constexpr ov::device::UUID make_uuid(uint16_t last_bytes) {
    ov::device::UUID uuid{};
    uuid.uuid[14] = static_cast<uint8_t>(last_bytes >> 8);
    uuid.uuid[15] = static_cast<uint8_t>(last_bytes & 0xff);
    return uuid;
}

constexpr ov::device::UUID uuid_a = make_uuid(0x000a);
constexpr ov::device::UUID uuid_b = make_uuid(0x000b);
// A tile has a UUID of its own, different from the UUID of its card
constexpr ov::device::UUID uuid_a_tile0 = make_uuid(0x0a00);

// Cards of the same model at different PCI addresses
constexpr pci_bus_info pci_card0{0, 0x03, 0, 0};
constexpr pci_bus_info pci_card1{0, 0x04, 0, 0};

struct grouping_case {
    std::string name;
    std::vector<device_candidate_info> candidates;
    std::vector<std::vector<device_candidate_id>> expected_groups;
};

std::string grouping_case_name(const testing::TestParamInfo<grouping_case>& info) {
    return info.param.name;
}

// The candidates are given in the order of enumeration, i.e. ordered by id, as group_device_candidates requires
const std::vector<grouping_case> grouping_cases = {
    // Two GPUs found through both backends are matched. The groups follow the enumeration of the most preferred
    // platform exposing their GPU, even if OpenCL enumerates the GPUs in another order.
    {"ordered_by_l0_enumeration",
     {candidate(l0(0), uuid_b, pci_card1), candidate(l0(1), uuid_a, pci_card0), candidate(ocl(0), uuid_a, pci_card0), candidate(ocl(1), uuid_b, pci_card1)},
     {{l0(0), ocl(1)}, {l0(1), ocl(0)}}},
    // A UUID alone cannot tell a GPU seen through two backends from cards of the same model sharing a UUID,
    // so the candidates without a PCI address match neither each other nor the candidate with the complete key
    {"pci_address_missing", {candidate(l0(0), uuid_a), candidate(ocl(0), uuid_a), candidate(other(0), uuid_a, pci_card0)}, {{l0(0)}, {ocl(0)}, {other(0)}}},
    // A PCI address alone does not identify a GPU either
    {"uuid_missing",
     {candidate(l0(0), std::nullopt, pci_card0), candidate(ocl(0), std::nullopt, pci_card0), candidate(other(0), uuid_a, pci_card0)},
     {{l0(0)}, {ocl(0)}, {other(0)}}},
    // The PCI addresses tell apart the cards of one platform sharing a UUID, so they are matched,
    // and the card found on one platform only is kept
    {"same_uuid_on_one_platform_told_apart_by_pci",
     {candidate(l0(0), uuid_a, pci_card0), candidate(ocl(0), uuid_a, pci_card0), candidate(ocl(1), uuid_a, pci_card1)},
     {{l0(0), ocl(0)}, {ocl(1)}}},
    // Level Zero may expose a tile of a card as a root device, while OpenCL exposes the whole card.
    // They share the PCI address of the card, but not its UUID.
    {"card_and_its_tile", {candidate(l0(0), uuid_a_tile0, pci_card0), candidate(ocl(0), uuid_a, pci_card0)}, {{l0(0)}, {ocl(0)}}},
    // A platform exposes a GPU once, so a UUID and a PCI address found twice on one platform do not identify one GPU.
    // The candidates of the other platforms are not matched with each other either, although each of them is found once.
    {"same_uuid_and_pci_twice_on_one_of_three_platforms",
     {candidate(l0(0), uuid_a, pci_card0),
      candidate(ocl(0), uuid_a, pci_card0),
      candidate(other(0), uuid_a, pci_card0),
      candidate(other(1), uuid_a, pci_card0)},
     {{l0(0)}, {ocl(0)}, {other(0)}, {other(1)}}},
};

}  // namespace

class sycl_device_candidate_grouping : public ::testing::TestWithParam<grouping_case> {};

TEST_P(sycl_device_candidate_grouping, groups_candidates_of_same_physical_device) {
    std::vector<std::vector<device_candidate_id>> groups;
    for (const auto& group : cldnn::sycl::group_device_candidates(GetParam().candidates)) {
        groups.emplace_back();
        for (const auto& member : group) {
            groups.back().push_back(member.id);
        }
    }
    EXPECT_THAT(groups, ::testing::ContainerEq(GetParam().expected_groups));
}

INSTANTIATE_TEST_SUITE_P(sycl_devices_test, sycl_device_candidate_grouping, ::testing::ValuesIn(grouping_cases), grouping_case_name);

namespace {

struct creation_case {
    std::string name;
    std::vector<std::vector<device_candidate_id>> groups;
    std::optional<device_candidate_id> successful_candidate;
    std::vector<device_candidate_id> expected_attempts;
};

const std::vector<creation_case> creation_cases = {
    {"tries_next_group_when_all_candidates_fail", {{l0(0), ocl(0)}, {l0(1), ocl(1)}}, l0(1), {l0(0), ocl(0), l0(1)}},
    {"falls_back_when_preferred_candidate_fails", {{l0(0), ocl(0)}}, ocl(0), {l0(0), ocl(0)}},
    {"creates_nothing_when_all_candidates_fail", {{l0(0), ocl(0)}}, std::nullopt, {l0(0), ocl(0)}},
};

// The groups to create devices from; create_device_per_group does not look at the identities
std::vector<std::vector<device_candidate_info>> unidentified_groups(const std::vector<std::vector<device_candidate_id>>& id_groups) {
    std::vector<std::vector<device_candidate_info>> groups;
    for (const auto& id_group : id_groups) {
        groups.emplace_back();
        for (const auto& id : id_group) {
            groups.back().push_back(candidate(id, std::nullopt));
        }
    }
    return groups;
}

}  // namespace

class sycl_device_creation : public ::testing::TestWithParam<creation_case> {};

TEST_P(sycl_device_creation, create_device_per_group) {
    const auto& param = GetParam();
    const device::ptr created = std::make_shared<dummy_device>(INTEL_VENDOR_ID, device_type::discrete_gpu, 0);
    std::vector<device_candidate_id> attempts;
    const auto create = [&](const device_candidate_info& info) -> device::ptr {
        attempts.push_back(info.id);
        if (info.id != param.successful_candidate) {
            OPENVINO_THROW("Device creation failure");
        }
        return created;
    };
    const auto devices = cldnn::sycl::create_device_per_group(unidentified_groups(param.groups), create);

    EXPECT_THAT(attempts, ::testing::ElementsAreArray(param.expected_attempts));
    if (param.successful_candidate) {
        EXPECT_THAT(devices, ::testing::ElementsAre(created));
    } else {
        EXPECT_THAT(devices, ::testing::IsEmpty());
    }
}

INSTANTIATE_TEST_SUITE_P(sycl_devices_test, sycl_device_creation, ::testing::ValuesIn(creation_cases), [](const testing::TestParamInfo<creation_case>& info) {
    return info.param.name;
});

namespace {

// A device which cannot be identified is still a candidate, and the next devices are still enumerated
TEST(sycl_devices_test, enumerate_platform_candidates_keeps_device_failing_identification) {
    const auto candidates = cldnn::sycl::enumerate_platform_candidates(
        ocl_platform_idx,
        2,
        [](size_t) {
            return true;
        },
        [](size_t device_idx) -> device_identity {
            if (device_idx == 0) {
                OPENVINO_THROW("PCI address query failure");
            }
            return {uuid_a, pci_card0};
        });

    ASSERT_EQ(candidates.size(), 2);
    EXPECT_EQ(candidates[0].id, ocl(0));
    EXPECT_FALSE(candidates[0].identity.uuid.has_value());
    EXPECT_FALSE(candidates[0].identity.pci_address.has_value());
    EXPECT_EQ(candidates[1].id, ocl(1));
    ASSERT_TRUE(candidates[1].identity.uuid.has_value());
    EXPECT_EQ(candidates[1].identity.uuid->uuid, uuid_a.uuid);
    EXPECT_EQ(candidates[1].identity.pci_address, std::optional<pci_bus_info>{pci_card0});
}

// A device which is not known to match the configuration is skipped like a device which does not match it,
// and only the candidates are identified
TEST(sycl_devices_test, enumerate_platform_candidates_skips_device_failing_configuration_check) {
    std::vector<size_t> identified;
    const auto candidates = cldnn::sycl::enumerate_platform_candidates(
        ocl_platform_idx,
        3,
        [](size_t device_idx) -> bool {
            if (device_idx == 0) {
                OPENVINO_THROW("Device type query failure");
            }
            return device_idx == 2;
        },
        [&](size_t device_idx) -> device_identity {
            identified.push_back(device_idx);
            return {uuid_a, pci_card0};
        });

    EXPECT_THAT(identified, ::testing::ElementsAre(size_t{2}));
    ASSERT_EQ(candidates.size(), 1);
    EXPECT_EQ(candidates[0].id, ocl(2));
    ASSERT_TRUE(candidates[0].identity.uuid.has_value());
    EXPECT_EQ(candidates[0].identity.uuid->uuid, uuid_a.uuid);
    EXPECT_EQ(candidates[0].identity.pci_address, std::optional<pci_bus_info>{pci_card0});
}

}  // namespace

#endif  // OV_GPU_WITH_SYCL_RT
