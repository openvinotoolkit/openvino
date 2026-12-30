// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#ifdef OV_GPU_WITH_ZE_RT

#include "ze_test_context.hpp"

#include "intel_gpu/runtime/device.hpp"
#include "intel_gpu/runtime/memory_caps.hpp"
#include "runtime/device_arch.hpp"
#include "runtime/ze/ze_device_detector.hpp"
#include "runtime/ze/ze_device.hpp"
#include "runtime/ze/ze_ocl_interop.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include <vector>

using namespace cldnn;
using namespace ze_tests;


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

TEST(ze_devices_test, sort_order_single_vendor) {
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

TEST(ze_devices_test, sort_order_two_vendors) {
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

TEST(ze_devices_test, sort_order_three_vendors) {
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

TEST(ze_devices_test, is_same_device) {
	ze::ze_device_detector device_detector;

	const bool initialize = false;
	auto devices = device_detector.get_available_devices(nullptr, nullptr, 0, std::numeric_limits<int>::max() /* ignore sub-devices */, initialize);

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

TEST(ze_devices_test, find_ze_driver_matches_device_driver) {
	ze::ze_device_detector device_detector;
	const bool initialize = false;
	auto devices = device_detector.get_available_devices(nullptr, nullptr, 0, std::numeric_limits<int>::max(), initialize);
	auto& interop = ze::ze_ocl_interop::get_instance();
	uint16_t count_devices_with_leo_support = 0;

	for (const auto& device : devices) {
		auto ze_device = std::dynamic_pointer_cast<ze::ze_device>(device.second);
		ASSERT_NE(ze_device, nullptr);
		if (!interop.check_support(ze_device->get_device().handle())) {
			continue;
		}
		count_devices_with_leo_support++;
		auto ocl_device = interop.find_ocl_device(ze_device->get_device().handle());
		EXPECT_EQ(interop.find_ze_driver(ocl_device), ze_device->get_driver().handle());
	}

	if (count_devices_with_leo_support == 0) {
		GTEST_SKIP() << "No Level Zero device with OpenCL interoperability found";
	}
}

TEST(ze_devices_test, on_demand_initialization) {
	ze::ze_device_detector device_detector;

	const bool initialize = false;
	auto devices = device_detector.get_available_devices(nullptr, nullptr, 0, std::numeric_limits<int>::max() /* ignore sub-devices */, initialize);

	if (devices.empty())
		GTEST_SKIP() << "No available devices found";

	for (const auto& device : devices) {
		auto ze_device = std::dynamic_pointer_cast<ze::ze_device>(device.second);
		ASSERT_NE(ze_device, nullptr);
		ASSERT_FALSE(ze_device->is_initialized());
		ASSERT_EQ(ze_device->get_context().is_empty(), true);
		ASSERT_TRUE(ze_device->get_device().handle() != nullptr);
		ASSERT_TRUE(ze_device->get_driver().handle() != nullptr);
		ASSERT_FALSE(ze_device->get_info().execution_units_count == 0);
		ASSERT_FALSE(ze_device->get_info().vendor_id == 0);
	}

	for (const auto& device : devices) {
		ASSERT_NO_THROW(device.second->initialize());
	}

	for (const auto& device : devices) {
		auto ze_device = std::dynamic_pointer_cast<ze::ze_device>(device.second);
		ASSERT_NE(ze_device, nullptr);
		ASSERT_TRUE(ze_device->is_initialized());
		ASSERT_TRUE(ze_device->get_device().handle() != nullptr);
		ASSERT_TRUE(ze_device->get_context().handle() != nullptr);
	}
}

TEST(ze_devices_test, user_context_initialization_not_implemented) {
	ze::ze_device_detector device_detector;

	const bool initialize = true;
	auto devices = device_detector.get_available_devices(nullptr, nullptr, 0, -1, initialize);

	if (devices.empty())
		GTEST_SKIP() << "No available devices found";

	auto initialized_device = std::dynamic_pointer_cast<ze::ze_device>(devices.begin()->second);
	ASSERT_NE(initialized_device, nullptr);
	auto user_context = initialized_device->get_context();
	ASSERT_TRUE(user_context.handle() != nullptr);

	ASSERT_ANY_THROW(device_detector.get_available_devices(user_context.handle(), nullptr, 0, std::numeric_limits<int>::max() /* ignore sub-devices */));
}

TEST(ze_devices_test, user_device_initialization_not_implemented) {
	ze::ze_device_detector device_detector;

	const bool initialize = true;
	auto devices = device_detector.get_available_devices(nullptr, nullptr, 0, -1, initialize);

	if (devices.empty())
		GTEST_SKIP() << "No available devices found";

	auto initialized_device = std::dynamic_pointer_cast<ze::ze_device>(devices.begin()->second);
	ASSERT_NE(initialized_device, nullptr);
	auto user_device = initialized_device->get_device();
	ASSERT_TRUE(user_device.handle() != nullptr);

	ASSERT_ANY_THROW(device_detector.get_available_devices(nullptr, user_device.handle(), 0, std::numeric_limits<int>::max() /* ignore sub-devices */));
}

TEST(ze_devices_test, arch_from_gfx_ver_mapping) {
	EXPECT_EQ(arch_from_gfx_ver(0x10DE, gfx_version{9, 0, 0}), gpu_arch::unknown);
	EXPECT_EQ(arch_from_gfx_ver(INTEL_VENDOR_ID, gfx_version{0, 0, 0}), gpu_arch::unknown);
	EXPECT_EQ(arch_from_gfx_ver(INTEL_VENDOR_ID, gfx_version{9, 0, 0}), gpu_arch::gen9);
	EXPECT_EQ(arch_from_gfx_ver(INTEL_VENDOR_ID, gfx_version{11, 0, 0}), gpu_arch::gen11);
	EXPECT_EQ(arch_from_gfx_ver(INTEL_VENDOR_ID, gfx_version{12, 0, 0}), gpu_arch::xe_lp);
	EXPECT_EQ(arch_from_gfx_ver(INTEL_VENDOR_ID, gfx_version{12, 50, 0}), gpu_arch::xe_hp);
	EXPECT_EQ(arch_from_gfx_ver(INTEL_VENDOR_ID, gfx_version{12, 55, 0}), gpu_arch::xe_hpg);
	EXPECT_EQ(arch_from_gfx_ver(INTEL_VENDOR_ID, gfx_version{12, 60, 0}), gpu_arch::xe_hpc);
	EXPECT_EQ(arch_from_gfx_ver(INTEL_VENDOR_ID, gfx_version{12, 70, 0}), gpu_arch::xe_hpg);
	EXPECT_EQ(arch_from_gfx_ver(INTEL_VENDOR_ID, gfx_version{12, 74, 0}), gpu_arch::xe_hpg);
	EXPECT_EQ(arch_from_gfx_ver(INTEL_VENDOR_ID, gfx_version{20, 4, 0}), gpu_arch::xe2);
	EXPECT_EQ(arch_from_gfx_ver(INTEL_VENDOR_ID, gfx_version{30, 0, 0}), gpu_arch::xe3);
	EXPECT_EQ(arch_from_gfx_ver(INTEL_VENDOR_ID, gfx_version{35, 10, 0}), gpu_arch::xe3p);
}

TEST(ze_devices_test, detected_intel_device_has_known_arch) {
	ze::ze_device_detector device_detector;
	const bool initialize = false;
	auto devices = device_detector.get_available_devices(nullptr, nullptr, 0, std::numeric_limits<int>::max(), initialize);

	if (devices.empty())
		GTEST_SKIP() << "No available devices found";

	for (const auto& device : devices) {
		const auto& info = device.second->get_info();
		if (info.vendor_id == INTEL_VENDOR_ID && info.gfx_ver.major >= 9) {
			const auto expected_arch = arch_from_gfx_ver(info.vendor_id, info.gfx_ver);
			EXPECT_EQ(info.arch, expected_arch);
			if (expected_arch != gpu_arch::unknown) {
				EXPECT_NE(info.arch, gpu_arch::unknown);
			}
		}
	}
}

#endif  // OV_GPU_WITH_ZE_RT
