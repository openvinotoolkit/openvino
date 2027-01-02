// Copyright (C) 2018-2027 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/core.hpp"

#include <gtest/gtest.h>

#include <fstream>
#include <thread>

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/file_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "dev/core_impl.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/runtime/device_id_parser.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/util/file_util.hpp"

namespace ov::test {

TEST(CoreTests, register_plugin_twice_appends_dispatch_group_candidate) {
    // register_plugin under an already-registered name appends a candidate (forming a group)
    // rather than throwing. Registration is lazy; group resolution is covered by functional tests.
    ov::Core core;
    core.register_plugin("test_plugin", "TEST_DEVICE");
    OV_ASSERT_NO_THROW(core.register_plugin("test_plugin_2", "TEST_DEVICE"));
}

TEST(CoreTests, Throw_on_register_plugins_twice) {
    ov::Core core;

    auto get_plugin_xml = [] {
        std::filesystem::path plugins_xml = "test_plugins.xml";
        std::ofstream file(plugins_xml);
        file << "<ie><plugins><plugin location=\"libtest_plugin.so\" name=\"TEST_DEVICE\"></plugin></plugins></ie>";
        file.flush();
        file.close();
        return plugins_xml;
    };

    const auto plugins_xml_path = get_plugin_xml();
    core.register_plugins(plugins_xml_path);
    OV_EXPECT_THROW(core.register_plugins(get_plugin_xml()),
                    ov::Exception,
                    ::testing::HasSubstr("Device with \"TEST_DEVICE\"  is already registered in the OpenVINO Runtime"));

    if (ov::util::file_exists(plugins_xml_path)) {
        std::ignore = std::filesystem::remove(plugins_xml_path);
    }
}

namespace {
// Writes `content` to a uniquely-named plugins.xml and returns its path.
std::filesystem::path write_plugins_xml(const std::string& file_name, const std::string& content) {
    std::filesystem::path plugins_xml = ov::test::utils::generateTestFilePrefix() + "_" + file_name;
    std::ofstream file(plugins_xml);
    file << content;
    file.flush();
    file.close();
    return plugins_xml;
}
}  // namespace

// Legacy single "location" attribute -> exactly one candidate (byte-for-byte the old path).
TEST(CoreTests_dispatch_group, Legacy_location_attribute_is_single_candidate) {
    ov::CoreImpl core;
    const auto xml = write_plugins_xml(
        "test_single_candidate.xml",
        "<ie><plugins><plugin location=\"libtest_plugin.so\" name=\"TEST_DEVICE\"></plugin></plugins></ie>");

    core.register_plugins_in_registry(xml, false);
    EXPECT_EQ(core.get_registered_candidate_count("TEST_DEVICE"), 1u);

    if (ov::util::file_exists(xml)) {
        std::ignore = std::filesystem::remove(xml);
    }
}

// Two ordered <location> children -> a 2-candidate dispatch group (order preserved).
TEST(CoreTests_dispatch_group, Two_location_children_is_dispatch_group) {
    ov::CoreImpl core;
    const auto xml = write_plugins_xml("test_dispatch_group.xml",
                                       "<ie><plugins>"
                                       "<plugin name=\"TEST_DEVICE\">"
                                       "<location>libtest_plugin_a.so</location>"
                                       "<location>libtest_plugin_b.so</location>"
                                       "</plugin>"
                                       "</plugins></ie>");

    core.register_plugins_in_registry(xml, false);
    EXPECT_EQ(core.get_registered_candidate_count("TEST_DEVICE"), 2u);

    if (ov::util::file_exists(xml)) {
        std::ignore = std::filesystem::remove(xml);
    }
}

// A single <location> child is equivalent to the legacy attribute: one candidate.
TEST(CoreTests_dispatch_group, Single_location_child_is_single_candidate) {
    ov::CoreImpl core;
    const auto xml = write_plugins_xml("test_single_location_child.xml",
                                       "<ie><plugins>"
                                       "<plugin name=\"TEST_DEVICE\">"
                                       "<location>libtest_plugin.so</location>"
                                       "</plugin>"
                                       "</plugins></ie>");

    core.register_plugins_in_registry(xml, false);
    EXPECT_EQ(core.get_registered_candidate_count("TEST_DEVICE"), 1u);

    if (ov::util::file_exists(xml)) {
        std::ignore = std::filesystem::remove(xml);
    }
}

// Mixing the "location" attribute and <location> children is rejected.
TEST(CoreTests_dispatch_group, Mixed_location_forms_throw) {
    ov::CoreImpl core;
    const auto xml = write_plugins_xml("test_mixed_location.xml",
                                       "<ie><plugins>"
                                       "<plugin location=\"libtest_plugin.so\" name=\"TEST_DEVICE\">"
                                       "<location>libtest_plugin_b.so</location>"
                                       "</plugin>"
                                       "</plugins></ie>");

    OV_EXPECT_THROW(core.register_plugins_in_registry(xml, false),
                    ov::Exception,
                    ::testing::HasSubstr("both a \"location\" attribute and <location> child elements"));

    if (ov::util::file_exists(xml)) {
        std::ignore = std::filesystem::remove(xml);
    }
}

// An unregistered device name reports zero candidates.
TEST(CoreTests_dispatch_group, Unregistered_device_has_zero_candidates) {
    ov::CoreImpl core;
    EXPECT_EQ(core.get_registered_candidate_count("NOT_REGISTERED"), 0u);
}

#ifdef OV_TEST_DISPATCH_MOCKS
// A registry next to its libraries, loaded by absolute path, is bundled. Probing mock_engine throws, it has no probe.
TEST(CoreTests_dispatch_group, Bundled_group_skips_probing_only_after_definitive_candidate) {
    const auto dir = ov::util::make_path(ov::test::utils::getExecutableDirectory());
    const auto lib = [&](const std::string& name) {
        return ov::util::make_plugin_library_name(dir, name + OV_BUILD_POSTFIX).string();
    };
    const auto xml = dir / (ov::test::utils::generateTestFilePrefix() + "_bundled_plugins.xml");
    std::ofstream(xml) << "<ie><plugins><plugin name=\"FAKE\"><location>" << lib("mock_dispatch_candidate_a")
                       << "</location><location>" << lib("mock_engine") << "</location></plugin></plugins></ie>";
    const auto core = std::make_shared<ov::CoreImpl>();
    core->register_plugins_in_registry(xml, true);
    const auto tag = [&] {
        return core->get_property("FAKE", "MOCK_CANDIDATE_TAG", {}).as<std::string>();
    };

    {
        const ov::test::utils::ScopedEnvVar enumeration("MOCK_DISPATCH_A_ENUM", "0,aa,100");
        OV_EXPECT_THROW(std::ignore = tag(), ov::Exception, ::testing::HasSubstr("enumeration probe"));
    }
    // The failed resolution cached nothing, so the first candidate is probed again.
    const ov::test::utils::ScopedEnvVar enumeration("MOCK_DISPATCH_A_ENUM", "0,aa,255");
    EXPECT_EQ(tag(), "A");

    std::ignore = std::filesystem::remove(xml);
}
#endif

TEST(CoreTests_get_plugin_path_from_xml, Use_abs_path_as_is) {
    auto xml_path = std::filesystem::path("path_to_plugins.xml");
    auto lib_path = std::filesystem::absolute("test_name.ext");  // CWD/test_name.ext
    for (auto&& as_abs_only : {true, false}) {
        const auto abs_path = ov::util::get_plugin_path(lib_path, xml_path, as_abs_only);
        EXPECT_TRUE(abs_path.is_absolute());
        EXPECT_EQ(abs_path, lib_path);
    }
}

TEST(CoreTests_get_plugin_path_from_xml, Convert_relative_path_as_relative_to_xmldir) {
    auto xml_path = std::filesystem::path("path_to_plugins.xml");
    auto lib_path = std::filesystem::path(".") / "test_name.ext";  // ./test_name.ext
    for (auto&& as_abs_only : {true, false}) {
        const auto abs_path = ov::util::get_plugin_path(lib_path, xml_path, as_abs_only);
        EXPECT_TRUE(abs_path.is_absolute());

        const auto ref_path = std::filesystem::absolute(std::filesystem::weakly_canonical(lib_path));
        EXPECT_EQ(abs_path, ref_path);  // XMLDIR/test_name.ext == CWD/test_name.ext
    }
}

TEST(CoreTests_get_plugin_path_from_xml, Convert_filename_to_abs_path_if_as_abs_only) {
    auto xml_path = std::filesystem::path("path_to_plugins.xml");
    auto name = std::filesystem::path("test_name.ext");               // test_name.ext
    auto abs_path = ov::util::get_plugin_path(name, xml_path, true);  // XMLDIR/libtest_name.ext.so
    EXPECT_TRUE(abs_path.is_absolute());

    auto lib_name = ov::util::make_plugin_library_name(name);
    auto ref_path = std::filesystem::absolute(std::filesystem::weakly_canonical(lib_name));
    EXPECT_EQ(abs_path, ref_path);  // XMLDIR/libtest_name.ext.so == CWD/libtest_name.ext.so
}

TEST(CoreTests_get_plugin_path_from_xml, Use_filename_if_not_as_abs_only) {
    auto xml_path = std::filesystem::path("path_to_plugins.xml");
    auto name = std::filesystem::path("test_name.ext");         // test_name.ext
    auto lib_name = ov::util::get_plugin_path(name, xml_path);  // libtest_name.ext.so
    auto ref_name = ov::util::make_plugin_library_name(name);
    EXPECT_EQ(lib_name, ref_name);
}

TEST(CoreTests_get_plugin_path, Use_abs_path_as_is) {
    auto lib_name = ov::util::make_plugin_library_name("test_name");  // libtest_name.so
    auto lib_path = std::filesystem::absolute(std::filesystem::weakly_canonical("." / lib_name));
    auto abs_path = ov::util::get_plugin_path(lib_path);
    EXPECT_TRUE(abs_path.is_absolute());
    EXPECT_EQ(abs_path, lib_path);
}

TEST(CoreTests_get_plugin_path, Relative_path_is_from_workdir) {
    auto lib_name = ov::util::make_plugin_library_name(".", "test_name");  // ./libtest_name.so
    auto abs_path = ov::util::get_plugin_path(lib_name);
    EXPECT_TRUE(abs_path.is_absolute());
    EXPECT_EQ(abs_path, std::filesystem::absolute(std::filesystem::weakly_canonical(lib_name)));
}

class CoreTests_get_plugin_path_Class : public ::testing::Test {
public:
    void SetUp() override {
        std::ofstream file(lib_path);
        file << "not empty";
        file.flush();
        file.close();
    }

    void TearDown() override {
        if (ov::util::file_exists(lib_path)) {
            std::ignore = std::filesystem::remove(lib_path);
        }
    }

    std::filesystem::path lib_name = ov::util::make_plugin_library_name("test_name");  // libtest_name.so
    std::filesystem::path lib_path =
        std::filesystem::absolute(std::filesystem::weakly_canonical(lib_name));  // /CWD/libtest_name.so
};

TEST_F(CoreTests_get_plugin_path_Class, Filename_is_from_workdir_if_exists) {
    auto abs_path = ov::util::get_plugin_path(lib_name);  // libtest_name.so -> CWD/libtest_name.so
    EXPECT_TRUE(abs_path.is_absolute());
    EXPECT_EQ(abs_path, std::filesystem::absolute(std::filesystem::weakly_canonical(lib_name)));
}

TEST(CoreTests_get_plugin_path, Use_filename_as_is_if_not_exist_in_workdir) {
    auto lib_name = "test_name.ext";
    auto abs_path = ov::util::get_plugin_path(lib_name);  // test_name.ext -> libtest_name.ext.so
    EXPECT_FALSE(abs_path.is_absolute());

    auto ref_path = ov::util::make_plugin_library_name(lib_name);
    EXPECT_EQ(abs_path, ref_path);
}

TEST(CoreTests_check_device_name, is_config_applicable) {
    // Single device
    ASSERT_EQ(ov::is_config_applicable("DEVICE", "DEVICE"), true);
    ASSERT_EQ(ov::is_config_applicable("DEVICE.", "DEVICE"), true);
    ASSERT_EQ(ov::is_config_applicable("DEVICE", "DEVICE."), true);
    ASSERT_EQ(ov::is_config_applicable("DEVICE.x", "DEVICE"), true);
    ASSERT_EQ(ov::is_config_applicable("DEVICE.x.y", "DEVICE"), true);
    ASSERT_EQ(ov::is_config_applicable("DEVICE.x", "DEVICE.x"), true);
    ASSERT_EQ(ov::is_config_applicable("DEVICE.x.y", "DEVICE.x"), true);  // sub-device and device
    ASSERT_EQ(ov::is_config_applicable("DEVICE", "DEVICE.x"), false);
    ASSERT_EQ(ov::is_config_applicable("DEVICE.x", "DEVICE.y"), false);
    ASSERT_EQ(ov::is_config_applicable("DEVICE.x.y", "DEVICE.y"), false);
    // HETERO
    ASSERT_EQ(ov::is_config_applicable("HETERO", "HETERO"), true);
    ASSERT_EQ(ov::is_config_applicable("HETERO.", "HETERO"), true);
    ASSERT_EQ(ov::is_config_applicable("HETERO", "HETERO."), true);
    ASSERT_EQ(ov::is_config_applicable("HETERO:DEVICE", "HETERO:DEVICE"), true);
    ASSERT_EQ(ov::is_config_applicable("HETERO:DEVICE.x", "HETERO:DEVICE.x"), true);
    ASSERT_EQ(ov::is_config_applicable("HETERO:DEVICE", "HETERO"), true);
    ASSERT_EQ(ov::is_config_applicable("HETERO:DEVICE.x", "HETERO"), true);
    ASSERT_EQ(ov::is_config_applicable("HETERO:DEVICE.x,DEVICE.y", "HETERO:DEVICE.x,DEVICE.y"), true);
    ASSERT_EQ(ov::is_config_applicable("HETERO:DEVICE.x", "HETERO:DEVICE.x,DEVICE.y"), false);
    ASSERT_EQ(ov::is_config_applicable("HETERO:DEVICE.x,DEVICE.y", "HETERO:DEVICE.x"), false);
    ASSERT_EQ(ov::is_config_applicable("HETERO:DEVICE", "HETERO:DEVICE.x"), false);
    ASSERT_EQ(ov::is_config_applicable("HETERO", "HETERO:DEVICE"), false);
    // MULTI
    ASSERT_EQ(ov::is_config_applicable("MULTI", "MULTI"), true);
    ASSERT_EQ(ov::is_config_applicable("MULTI.", "MULTI"), true);
    ASSERT_EQ(ov::is_config_applicable("MULTI", "MULTI."), true);
    ASSERT_EQ(ov::is_config_applicable("MULTI:DEVICE", "MULTI:DEVICE"), true);
    ASSERT_EQ(ov::is_config_applicable("MULTI:DEVICE.x", "MULTI:DEVICE.x"), true);
    ASSERT_EQ(ov::is_config_applicable("MULTI:DEVICE", "MULTI"), true);
    ASSERT_EQ(ov::is_config_applicable("MULTI:DEVICE.x", "MULTI"), true);
    ASSERT_EQ(ov::is_config_applicable("MULTI:DEVICE.x,DEVICE.y", "MULTI:DEVICE.x,DEVICE.y"), true);
    ASSERT_EQ(ov::is_config_applicable("MULTI:DEVICE.x", "MULTI:DEVICE.x,DEVICE.y"), false);
    ASSERT_EQ(ov::is_config_applicable("MULTI:DEVICE.x,DEVICE.y", "MULTI:DEVICE.x"), false);
    ASSERT_EQ(ov::is_config_applicable("MULTI:DEVICE", "MULTI:DEVICE.x"), false);
    ASSERT_EQ(ov::is_config_applicable("MULTI", "MULTI:DEVICE"), false);
    // AUTO
    ASSERT_EQ(ov::is_config_applicable("AUTO", "AUTO"), true);
    ASSERT_EQ(ov::is_config_applicable("AUTO.", "AUTO"), true);
    ASSERT_EQ(ov::is_config_applicable("AUTO", "AUTO."), true);
    ASSERT_EQ(ov::is_config_applicable("AUTO:DEVICE", "AUTO:DEVICE"), true);
    ASSERT_EQ(ov::is_config_applicable("AUTO:DEVICE.x", "AUTO:DEVICE.x"), true);
    ASSERT_EQ(ov::is_config_applicable("AUTO:DEVICE.x,DEVICE.y", "AUTO:DEVICE.x,DEVICE.y"), true);
    ASSERT_EQ(ov::is_config_applicable("AUTO:DEVICE", "AUTO"), true);
    ASSERT_EQ(ov::is_config_applicable("AUTO:DEVICE.x", "AUTO"), true);
    ASSERT_EQ(ov::is_config_applicable("AUTO:DEVICE.x", "AUTO:DEVICE.x,DEVICE.y"), false);
    ASSERT_EQ(ov::is_config_applicable("AUTO:DEVICE.x,DEVICE.y", "AUTO:DEVICE.x"), false);
    ASSERT_EQ(ov::is_config_applicable("AUTO:DEVICE", "AUTO:DEVICE.x"), false);
    ASSERT_EQ(ov::is_config_applicable("AUTO", "AUTO:DEVICE"), false);
    // BATCH
    ASSERT_EQ(ov::is_config_applicable("BATCH", "BATCH"), true);
    ASSERT_EQ(ov::is_config_applicable("BATCH.", "BATCH"), true);
    ASSERT_EQ(ov::is_config_applicable("BATCH", "BATCH."), true);
    ASSERT_EQ(ov::is_config_applicable("BATCH:DEVICE", "BATCH:DEVICE"), true);
    ASSERT_EQ(ov::is_config_applicable("BATCH:DEVICE.x", "BATCH:DEVICE.x"), true);
    ASSERT_EQ(ov::is_config_applicable("BATCH:DEVICE", "BATCH"), true);
    ASSERT_EQ(ov::is_config_applicable("BATCH:DEVICE.x", "BATCH"), true);
    ASSERT_EQ(ov::is_config_applicable("BATCH:DEVICE.x", "BATCH:DEVICE.x,DEVICE.y"), false);
    ASSERT_EQ(ov::is_config_applicable("BATCH:DEVICE.x,DEVICE.y", "BATCH:DEVICE.x"), false);
    ASSERT_EQ(ov::is_config_applicable("BATCH:DEVICE.x", "BATCH:DEVICE.y"), false);
    ASSERT_EQ(ov::is_config_applicable("BATCH", "BATCH:DEVICE"), false);
}

TEST(CoreTests, check_if_virtual_device) {
    ASSERT_EQ(ov::is_virtual_device("DEVICE"), false);
    ASSERT_EQ(ov::is_virtual_device("DEVICE.x"), false);
    ASSERT_EQ(ov::is_virtual_device("DEVICE.AUTO_DETECT"), false);
    // AUTO
    ASSERT_EQ(ov::is_virtual_device("AUTO"), true);
    ASSERT_EQ(ov::is_virtual_device("AUTO:DEVICE"), true);
    ASSERT_EQ(ov::is_virtual_device("AUTO:DEVICE,DEVICE"), true);
    ASSERT_EQ(ov::is_virtual_device("AUTO:DEVICE.x"), true);
    ASSERT_EQ(ov::is_virtual_device("AUTO:DEVICE.AUTO_DETECT"), true);
    ASSERT_EQ(ov::is_virtual_device("AUTO:DEVICE.AUTO_DETECT, DEVICE.x"), true);
    ASSERT_EQ(ov::is_virtual_device("AUTO:DEVICE.HETERO_DETECT, DEVICE.x"), true);
    ASSERT_EQ(ov::is_virtual_device("AUTO:DEVICE.BATCH_DETECT, DEVICE.x"), true);

    // MULTI
    ASSERT_EQ(ov::is_virtual_device("MULTI"), true);
    ASSERT_EQ(ov::is_virtual_device("MULTI:DEVICE"), true);
    ASSERT_EQ(ov::is_virtual_device("MULTI:DEVICE,DEVICE"), true);
    ASSERT_EQ(ov::is_virtual_device("MULTI:DEVICE.x"), true);
    ASSERT_EQ(ov::is_virtual_device("MULTI:DEVICE.AUTO_DETECT"), true);
    ASSERT_EQ(ov::is_virtual_device("MULTI:DEVICE.MULTI_DETECT, DEVICE.x"), true);
    ASSERT_EQ(ov::is_virtual_device("MULTI:DEVICE.HETERO_DETECT, DEVICE.x"), true);
    ASSERT_EQ(ov::is_virtual_device("MULTI:DEVICE.BATCH_DETECT, DEVICE.x"), true);

    // HETERO
    ASSERT_EQ(ov::is_virtual_device("HETERO"), true);
    ASSERT_EQ(ov::is_virtual_device("HETERO:DEVICE"), true);
    ASSERT_EQ(ov::is_virtual_device("HETERO:DEVICE,DEVICE"), true);
    ASSERT_EQ(ov::is_virtual_device("HETERO:DEVICE.x"), true);
    ASSERT_EQ(ov::is_virtual_device("HETERO:DEVICE.AUTO_DETECT"), true);
    ASSERT_EQ(ov::is_virtual_device("HETERO:DEVICE.MULTI_DETECT, DEVICE.x"), true);
    ASSERT_EQ(ov::is_virtual_device("HETERO:DEVICE.HETERO_DETECT, DEVICE.x"), true);
    ASSERT_EQ(ov::is_virtual_device("HETERO:DEVICE.BATCH_DETECT, DEVICE.x"), true);

    // BATCH
    ASSERT_EQ(ov::is_virtual_device("BATCH"), true);
    ASSERT_EQ(ov::is_virtual_device("BATCH:DEVICE"), true);
    ASSERT_EQ(ov::is_virtual_device("BATCH:DEVICE.x"), true);
    ASSERT_EQ(ov::is_virtual_device("BATCH:DEVICE.AUTO_DETECT"), true);
    ASSERT_EQ(ov::is_virtual_device("BATCH:DEVICE.MULTI_DETECT"), true);
    ASSERT_EQ(ov::is_virtual_device("BATCH:DEVICE.HETERO_DETECT"), true);
    ASSERT_EQ(ov::is_virtual_device("BATCH:DEVICE.BATCH_DETECT"), true);

    // MP: the exact name or an MP: prefix only
    ASSERT_EQ(ov::is_virtual_device("MP"), true);
    ASSERT_EQ(ov::is_virtual_device("MP:DEVICE.x"), true);
    ASSERT_EQ(ov::is_virtual_device("MP:DEVICE.x,DEVICE.y"), true);
    ASSERT_EQ(ov::is_virtual_device("MPU"), false);
    ASSERT_EQ(ov::is_virtual_device("MPU.0"), false);
    ASSERT_EQ(ov::is_virtual_device("MP.0"), false);
    ASSERT_EQ(ov::is_virtual_device("DEVICE:MP"), false);
}

// As with HETERO:, MULTI:, AUTO: and BATCH:, properties belong to MP itself, not to "MP:<devices>".
TEST(CoreTests, rejects_properties_of_mp_with_its_devices) {
    ov::CoreImpl core;
    OV_EXPECT_THROW(core.set_property("MP:DEVICE.0,DEVICE.1", ov::AnyMap{}),
                    ov::Exception,
                    ::testing::HasSubstr("set_property is supported only for MP itself (without devices)"));
    OV_EXPECT_THROW(std::ignore = core.get_property("MP:DEVICE.0,DEVICE.1", ov::supported_properties.name(), {}),
                    ov::Exception,
                    ::testing::HasSubstr("You can only get_property of the MP itself (without devices)"));
}

TEST(CoreTests_parse_device_config, get_device_config) {
    auto check_parsed_config = [&](const std::string& device,
                                   const ov::AnyMap& config,
                                   const std::string& expected_device,
                                   const ov::AnyMap& expected_config) {
        auto parsed = ov::parse_device_name_into_config(device, config);
        ASSERT_EQ(parsed.m_device_name, expected_device);
        ASSERT_EQ(ov::Any(parsed.m_config).as<std::string>(), ov::Any(expected_config).as<std::string>());
    };
    // Single device
    check_parsed_config("DEVICE.0", ov::AnyMap{}, "DEVICE", ov::AnyMap{ov::device::id("0")});
    // simple flattening
    check_parsed_config("DEVICE",
                        ov::AnyMap{ov::device::properties("DEVICE", ov::log::level(ov::log::Level::ERR))},
                        "DEVICE",
                        ov::AnyMap{ov::log::level(ov::log::Level::ERR)});
    // sub-property has flattened, property is kept as is, device_id is moved to property
    check_parsed_config(
        "DEVICE.X",
        ov::AnyMap{ov::num_streams(5), ov::device::properties("DEVICE", ov::log::level(ov::log::Level::ERR))},
        "DEVICE",
        ov::AnyMap{ov::device::id("X"), ov::num_streams(5), ov::log::level(ov::log::Level::ERR)});
    // explicit device sub-property has higher priority than ov::AnyMap
    check_parsed_config(
        "DEVICE",
        ov::AnyMap{ov::device::properties("DEVICE", ov::log::level(ov::log::Level::ERR)),
                   ov::device::properties(ov::AnyMap{{"DEVICE", ov::AnyMap{ov::log::level(ov::log::Level::WARNING)}}})},
        "DEVICE",
        ov::AnyMap{ov::log::level(ov::log::Level::ERR)});
    // property always has higher priority than sub-property
    check_parsed_config(
        "DEVICE",
        ov::AnyMap{ov::log::level(ov::log::Level::DEBUG),
                   ov::device::properties("DEVICE", ov::log::level(ov::log::Level::ERR)),
                   ov::device::properties(ov::AnyMap{{"DEVICE", ov::AnyMap{ov::log::level(ov::log::Level::WARNING)}}})},
        "DEVICE",
        ov::AnyMap{ov::log::level(ov::log::Level::ERR)});
    // DEVICE.X is not applicable for DEVICE
    check_parsed_config(
        "DEVICE",
        ov::AnyMap{ov::device::properties("DEVICE.X", ov::log::level(ov::log::Level::ERR)),
                   ov::device::properties(ov::AnyMap{{"DEVICE", ov::AnyMap{ov::log::level(ov::log::Level::WARNING)}}})},
        "DEVICE",
        ov::AnyMap{ov::log::level(ov::log::Level::WARNING)});
    // properties for another device (for example, MULTI) are dropped
    check_parsed_config("DEVICE",
                        ov::AnyMap{ov::device::properties("MULTI", ov::log::level(ov::log::Level::ERR))},
                        "DEVICE",
                        ov::AnyMap{});

    check_parsed_config("DEVICE.0",
                        ov::AnyMap{ov::device::properties("DEVICE", ov::log::level(ov::log::Level::ERR)),
                                   ov::device::properties(
                                       ov::AnyMap{{"DEVICE.0", ov::AnyMap{ov::log::level(ov::log::Level::WARNING)}}})},
                        "DEVICE",
                        ov::AnyMap{ov::device::id(0), ov::log::level(ov::log::Level::WARNING)});
    check_parsed_config("DEVICE.0.1",
                        ov::AnyMap{ov::device::properties("DEVICE.0.1", ov::log::level(ov::log::Level::INFO)),
                                   ov::device::properties(
                                       ov::AnyMap{{"DEVICE.0", ov::AnyMap{ov::log::level(ov::log::Level::WARNING)}}})},
                        "DEVICE",
                        ov::AnyMap{ov::device::id("0.1"), ov::log::level(ov::log::Level::INFO)});

    // device ID mismatch
    EXPECT_THROW(ov::parse_device_name_into_config("DEVICE.X", ov::AnyMap{ov::device::id("Y")}), ov::Exception);

    // HETERO
    check_parsed_config("HETERO:DEVICE", ov::AnyMap{}, "HETERO", ov::AnyMap{ov::device::priorities("DEVICE")});
    check_parsed_config(
        "HETERO:DEVICE",
        ov::AnyMap{ov::device::properties("ANOTHER_DEVICE", ov::log::level(ov::log::Level::ERR))},
        "HETERO",
        ov::AnyMap{
            ov::device::priorities("DEVICE"),
            ov::device::properties(ov::AnyMap{{"ANOTHER_DEVICE", ov::AnyMap{ov::log::level(ov::log::Level::ERR)}}})});
    check_parsed_config(
        "HETERO:DEVICE",
        ov::AnyMap{ov::device::properties("HETERO", ov::log::level(ov::log::Level::WARNING)),
                   ov::device::properties("ANOTHER_DEVICE", ov::log::level(ov::log::Level::ERR))},
        "HETERO",
        ov::AnyMap{
            ov::device::priorities("DEVICE"),
            ov::log::level(ov::log::Level::WARNING),
            ov::device::properties(ov::AnyMap{{"ANOTHER_DEVICE", ov::AnyMap{ov::log::level(ov::log::Level::ERR)}}})});
    check_parsed_config(
        "HETERO:DEVICE",
        ov::AnyMap{ov::device::properties("DEVICE", ov::log::level(ov::log::Level::ERR)),
                   ov::device::properties(ov::AnyMap{{"DEVICE", ov::AnyMap{ov::num_streams(5)}}})},
        "HETERO",
        ov::AnyMap{ov::device::priorities("DEVICE"),
                   ov::device::properties(
                       ov::AnyMap{{"DEVICE", ov::AnyMap{ov::log::level(ov::log::Level::ERR), ov::num_streams(5)}}})});
    check_parsed_config(
        "HETERO:DEVICE",
        ov::AnyMap{ov::device::properties("DEVICE", ov::log::level(ov::log::Level::ERR)),
                   ov::device::properties(ov::AnyMap{{"DEVICE", ov::AnyMap{ov::log::level(ov::log::Level::WARNING)}}})},
        "HETERO",
        ov::AnyMap{ov::device::priorities("DEVICE"),
                   ov::device::properties(ov::AnyMap{{"DEVICE", ov::AnyMap{ov::log::level(ov::log::Level::ERR)}}})});
    // device priorities mismatch
    EXPECT_THROW(
        ov::parse_device_name_into_config("HETERO:DEVICE", ov::AnyMap{ov::device::priorities("ANOTHER_DEVICE")}),
        ov::Exception);

    // MULTI
    check_parsed_config("MULTI:DEVICE", ov::AnyMap{}, "MULTI", ov::AnyMap{ov::device::priorities("DEVICE")});
    check_parsed_config(
        "MULTI:DEVICE",
        ov::AnyMap{ov::device::properties("DEVICE", ov::log::level(ov::log::Level::ERR))},
        "MULTI",
        ov::AnyMap{ov::device::priorities("DEVICE"),
                   ov::device::properties(ov::AnyMap{{"DEVICE", ov::AnyMap{ov::log::level(ov::log::Level::ERR)}}})});
    check_parsed_config(
        "MULTI:DEVICE",
        ov::AnyMap{ov::device::properties("DEVICE", ov::log::level(ov::log::Level::ERR)),
                   ov::device::properties(ov::AnyMap{{"DEVICE", ov::AnyMap{ov::num_streams(5)}}})},
        "MULTI",
        ov::AnyMap{ov::device::priorities("DEVICE"),
                   ov::device::properties(
                       ov::AnyMap{{"DEVICE", ov::AnyMap{ov::log::level(ov::log::Level::ERR), ov::num_streams(5)}}})});
    check_parsed_config(
        "MULTI:DEVICE",
        ov::AnyMap{ov::device::properties("DEVICE", ov::log::level(ov::log::Level::ERR)),
                   ov::device::properties(ov::AnyMap{{"DEVICE", ov::AnyMap{ov::log::level(ov::log::Level::WARNING)}}})},
        "MULTI",
        ov::AnyMap{ov::device::priorities("DEVICE"),
                   ov::device::properties(ov::AnyMap{{"DEVICE", ov::AnyMap{ov::log::level(ov::log::Level::ERR)}}})});

    // AUTO
    check_parsed_config("AUTO:DEVICE", ov::AnyMap{}, "AUTO", ov::AnyMap{ov::device::priorities("DEVICE")});
    check_parsed_config(
        "AUTO:DEVICE",
        ov::AnyMap{ov::device::properties("DEVICE", ov::log::level(ov::log::Level::ERR))},
        "AUTO",
        ov::AnyMap{ov::device::priorities("DEVICE"),
                   ov::device::properties(ov::AnyMap{{"DEVICE", ov::AnyMap{ov::log::level(ov::log::Level::ERR)}}})});
    check_parsed_config(
        "AUTO:DEVICE",
        ov::AnyMap{ov::device::properties("DEVICE", ov::log::level(ov::log::Level::ERR)),
                   ov::device::properties(ov::AnyMap{{"DEVICE", ov::AnyMap{ov::num_streams(5)}}})},
        "AUTO",
        ov::AnyMap{ov::device::priorities("DEVICE"),
                   ov::device::properties(
                       ov::AnyMap{{"DEVICE", ov::AnyMap{ov::log::level(ov::log::Level::ERR), ov::num_streams(5)}}})});
    check_parsed_config(
        "AUTO:DEVICE",
        ov::AnyMap{ov::device::properties("DEVICE", ov::log::level(ov::log::Level::ERR)),
                   ov::device::properties(ov::AnyMap{{"DEVICE", ov::AnyMap{ov::log::level(ov::log::Level::WARNING)}}})},
        "AUTO",
        ov::AnyMap{ov::device::priorities("DEVICE"),
                   ov::device::properties(ov::AnyMap{{"DEVICE", ov::AnyMap{ov::log::level(ov::log::Level::ERR)}}})});

    // BATCH
    check_parsed_config("BATCH:DEVICE", ov::AnyMap{}, "BATCH", ov::AnyMap{{ov::device::priorities.name(), "DEVICE"}});
    check_parsed_config(
        "BATCH:DEVICE",
        ov::AnyMap{ov::device::properties("DEVICE", ov::log::level(ov::log::Level::ERR))},
        "BATCH",
        ov::AnyMap{std::make_pair<std::string, ov::Any>(ov::device::priorities.name(), "DEVICE"),
                   ov::device::properties(ov::AnyMap{{"DEVICE", ov::AnyMap{ov::log::level(ov::log::Level::ERR)}}})});
    check_parsed_config(
        "BATCH:DEVICE",
        ov::AnyMap{ov::device::properties("DEVICE", ov::log::level(ov::log::Level::ERR)),
                   ov::device::properties(ov::AnyMap{{"DEVICE", ov::AnyMap{ov::num_streams(5)}}})},
        "BATCH",
        ov::AnyMap{std::make_pair<std::string, ov::Any>(ov::device::priorities.name(), "DEVICE"),
                   ov::device::properties(
                       ov::AnyMap{{"DEVICE", ov::AnyMap{ov::log::level(ov::log::Level::ERR), ov::num_streams(5)}}})});
    check_parsed_config(
        "BATCH:DEVICE",
        ov::AnyMap{ov::device::properties("DEVICE", ov::log::level(ov::log::Level::ERR)),
                   ov::device::properties(ov::AnyMap{{"DEVICE", ov::AnyMap{ov::log::level(ov::log::Level::WARNING)}}})},
        "BATCH",
        ov::AnyMap{std::make_pair<std::string, ov::Any>(ov::device::priorities.name(), "DEVICE"),
                   ov::device::properties(ov::AnyMap{{"DEVICE", ov::AnyMap{ov::log::level(ov::log::Level::ERR)}}})});

    // MIX
    check_parsed_config(
        "HETERO",
        ov::AnyMap{ov::device::properties("HETERO", ov::device::priorities("MULTI,DEVICE")),
                   ov::device::properties("MULTI", ov::device::priorities("DEVICE"))},
        "HETERO",
        ov::AnyMap{ov::device::priorities("MULTI,DEVICE"),
                   ov::device::properties(ov::AnyMap{{"MULTI", ov::AnyMap{ov::device::priorities("DEVICE")}}})});

    // MP: the device list becomes the priorities, device properties are kept for the ranks, core properties stay
    check_parsed_config("MP:DEVICE.0,DEVICE.1",
                        ov::AnyMap{},
                        "MP",
                        ov::AnyMap{ov::device::priorities("DEVICE.0,DEVICE.1")});
    check_parsed_config(
        "MP:DEVICE.0,DEVICE.1",
        ov::AnyMap{ov::cache_dir("cache"), ov::device::properties("DEVICE", ov::log::level(ov::log::Level::ERR))},
        "MP",
        ov::AnyMap{ov::cache_dir("cache"),
                   ov::device::priorities("DEVICE.0,DEVICE.1"),
                   ov::device::properties(ov::AnyMap{{"DEVICE", ov::AnyMap{ov::log::level(ov::log::Level::ERR)}}})});
    // MPU is a hardware device: no priorities, core properties removed
    check_parsed_config("MPU.0", ov::AnyMap{ov::cache_dir("cache")}, "MPU", ov::AnyMap{ov::device::id("0")});

    // invalid device name with characters after parenthesis except comma
    EXPECT_THROW(ov::parse_device_name_into_config("DEVICE(0)ov", ov::AnyMap{}), ov::Exception);
    EXPECT_THROW(ov::parse_device_name_into_config("MULTI:DEVICE(0)ov,DEVICE(1)", ov::AnyMap{}), ov::Exception);
    EXPECT_THROW(ov::parse_device_name_into_config("MULTI:DEVICE(0),DEVICE(1),", ov::AnyMap{}), ov::Exception);
}

TEST(CoreTests_parse_device_config, get_batch_device_name) {
    EXPECT_STREQ(ov::DeviceIDParser::get_batch_device("CPU").c_str(), "CPU");
    EXPECT_STREQ(ov::DeviceIDParser::get_batch_device("GPU(4)").c_str(), "GPU");

    OV_EXPECT_THROW(ov::DeviceIDParser::get_batch_device("-CPU"),
                    ov::Exception,
                    ::testing::HasSubstr("Invalid device name '-CPU' for BATCH"));
    OV_EXPECT_THROW(ov::DeviceIDParser::get_batch_device("CPU(0)-"),
                    ov::Exception,
                    ::testing::HasSubstr("Invalid device name 'CPU(0)-' for BATCH"));
    OV_EXPECT_THROW(ov::DeviceIDParser::get_batch_device("GPU(4),CPU"),
                    ov::Exception,
                    ::testing::HasSubstr("BATCH accepts only one device in list but got 'GPU(4),CPU'"));
    OV_EXPECT_THROW(ov::DeviceIDParser::get_batch_device("CPU,GPU"),
                    ov::Exception,
                    ::testing::HasSubstr("BATCH accepts only one device in list but got 'CPU,GPU'"));
}

class ApplyAutoBatchThreading : public testing::Test {
public:
    static void runParallel(std::function<void(void)> func,
                            const unsigned int iterations = 50,
                            const unsigned int threadsNum = 24) {
        std::vector<std::thread> threads(threadsNum);
        for (auto& thread : threads) {
            thread = std::thread([&]() {
                for (unsigned int i = 0; i < iterations; ++i) {
                    func();
                }
            });
        }
        for (auto& thread : threads) {
            if (thread.joinable())
                thread.join();
        }
    }
};

// Tested function: apply_auto_batch
TEST_F(ApplyAutoBatchThreading, ApplyAutoBatch) {
    ov::CoreImpl core;
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 2, 3, 4});
    ov::Output<ov::Node> intermediate = input->output(0);
    for (size_t i = 0; i < 100; ++i)
        intermediate = std::make_shared<ov::op::v0::Relu>(input)->output(0);
    auto output = std::make_shared<ov::op::v0::Result>(intermediate);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{output}, ov::ParameterVector{input});
    std::string device = "GPU";
    ov::AnyMap config;
    runParallel([&]() {
        core.apply_auto_batching(model, device, config);
    });
}

// Core-level property validation tests (require device availability)

TEST(CorePropertyValidation, SetPropertyRejectsNegativeNumRequests) {
    ov::Core core;
    std::string device = "CPU";

    try {
        std::ignore = core.get_property(device, ov::available_devices);
    } catch (...) {
        device = "GPU";
        try {
            std::ignore = core.get_property(device, ov::available_devices);
        } catch (...) {
            GTEST_SKIP() << "No suitable device (CPU/GPU) available in this test environment";
        }
    }

    OV_EXPECT_THROW(core.set_property(device, ov::hint::num_requests(-1)),
                    ov::Exception,
                    testing::HasSubstr("negative"));
}

}  // namespace ov::test
