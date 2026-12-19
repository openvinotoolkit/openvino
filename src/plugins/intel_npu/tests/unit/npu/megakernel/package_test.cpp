// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// A Package read from a directory on a device that is not the NPU: what it asks the device for, where it puts the
// weights, and what it refuses by name. These tests run on the host with no NPU.

#include <gtest/gtest.h>

#include "megakernel_test_utils.hpp"

namespace intel_npu::megakernel::test {
namespace {

using ::testing::HasSubstr;

constexpr const char* kNoException = "<no exception>";

TEST(MegakernelPackage, AsksTheDeviceForWhatTheManifestSays) {
    TempPackage dir;
    const auto loaded = load(dir);
    EXPECT_EQ(loaded.spec.deviceKey, "5010");
    EXPECT_EQ(loaded.spec.tiles, 1u);
    EXPECT_EQ(loaded.spec.shavesPerTile, 2u);
    EXPECT_EQ(loaded.spec.scratchBytes, 65536u);
    EXPECT_EQ(loaded.spec.compilerBarriers, kFirstKernelBarrier)
        << "the compiler is told where the kernels' barriers start";
}

TEST(MegakernelPackage, TheCompilerIsNotAskedToLeaveBarriersWhenTheManifestSaysZero) {
    TempPackage dir(replaceFirst(fixtureJson(), R"("first_kernel_barrier":12)", R"("first_kernel_barrier":0)"));
    EXPECT_EQ(load(dir).spec.compilerBarriers, 0u);
}

TEST(MegakernelPackage, CompilesTheDecodeAndThePrefillKernel) {
    TempPackage dir;
    const auto loaded = load(dir);
    EXPECT_EQ(loaded.device->kernels, (std::vector<std::string>{"decode", "prefill"}));
    EXPECT_EQ(loaded.device->kernelSizes, (std::vector<std::size_t>{10, 11})) << "the bytes of the kernel files";
    EXPECT_EQ(loaded.package->kernelCount(), 2u);
    EXPECT_EQ(loaded.package->kernel(kDecodeKernel)->name(), "decode");
    EXPECT_EQ(loaded.package->kernel(kPrefillKernel)->name(), "prefill");
}

TEST(MegakernelPackage, LoadsEveryWeightIntoItsOwnMemory) {
    TempPackage dir;
    const auto loaded = load(dir);
    const auto& package = *loaded.package;
    const auto filled = [](const std::uint8_t* p, std::size_t n, std::uint8_t value) {
        for (std::size_t i = 0; i < n; ++i) {
            if (p[i] != value) {
                return false;
            }
        }
        return true;
    };
    EXPECT_TRUE(filled(package.weight(-1, "embed"), kWeightBytes, weightFill(-1, "embed")));
    EXPECT_TRUE(filled(package.weight(0, "wq"), kWeightBytes, weightFill(0, "wq")));
    EXPECT_TRUE(filled(package.weight(1, "wq"), kWeightBytes, weightFill(1, "wq")));
    EXPECT_NE(static_cast<const void*>(package.weight(0, "wq")), static_cast<const void*>(package.weight(1, "wq")));
    EXPECT_NE(loaded.device->deviceAddress(package.weight(0, "wq")),
              loaded.device->deviceAddress(package.weight(1, "wq")));
}

TEST(MegakernelPackage, AWeightTheKernelsDoNotReadIsRefusedByName) {
    TempPackage dir;
    const auto loaded = load(dir);
    EXPECT_THAT(refusal([&] {
                    loaded.package->weight(0, "nope");
                }),
                HasSubstr("no weight nope for layer 0"));
    EXPECT_THAT(refusal([&] {
                    loaded.package->weight(5, "wq");
                }),
                HasSubstr("no weight wq for layer 5"));
    EXPECT_THAT(refusal([&] {
                    loaded.package->scratch("nope");
                }),
                HasSubstr("no scratch nope"));
}

TEST(MegakernelPackage, ScratchAndZeroedMemoryAreCleared) {
    TempPackage dir;
    const auto loaded = load(dir);
    const auto* scratch = static_cast<const std::uint8_t*>(loaded.package->scratch("scr"));
    for (std::size_t i = 0; i < 128; ++i) {
        ASSERT_EQ(scratch[i], 0) << "byte " << i;
    }
    const auto* zeroed = static_cast<const std::uint8_t*>(loaded.package->allocateZeroed(40));
    for (std::size_t i = 0; i < 40; ++i) {
        ASSERT_EQ(zeroed[i], 0) << "byte " << i;
    }
}

TEST(MegakernelPackage, ANewPackageIsSafeToLaunch) {
    TempPackage dir;
    EXPECT_FALSE(load(dir).package->unsafe().load());
}

struct BadIndex {
    const char* what;
    const char* index;     // the new index.txt
    const char* mentions;  // the message names this
};

class MegakernelPackageIndex : public ::testing::TestWithParam<BadIndex> {};

TEST_P(MegakernelPackageIndex, IsRefusedByTheNameOfTheProblem) {
    const auto& c = GetParam();
    TempPackage dir;
    dir.write("index.txt", c.index);
    EXPECT_THAT(refusal([&] {
                    load(dir);
                }),
                HasSubstr(c.mentions))
        << c.what;
}

INSTANTIATE_TEST_SUITE_P(
    Rows,
    MegakernelPackageIndex,
    ::testing::Values(
        BadIndex{"a tensor of another size",
                 "globals.bin embed 0 64\nlayer_00.bin wq 0 32\nlayer_01.bin wq 0 64\n",
                 "the kernels read 64"},
        BadIndex{"an offset that is not aligned",
                 "globals.bin embed 0 64\nlayer_00.bin wq 32 64\nlayer_01.bin wq 0 64\n",
                 "-byte aligned"},
        BadIndex{"a tensor the kernels do not read",
                 "globals.bin embed 0 64\nglobals.bin extra 64 8\nlayer_00.bin wq 0 64\nlayer_01.bin wq 0 64\n",
                 "unexpected or duplicate tensor extra"},
        BadIndex{"a tensor listed twice",
                 "globals.bin embed 0 64\nlayer_00.bin wq 0 64\nlayer_00.bin wq 0 64\nlayer_01.bin wq 0 64\n",
                 "unexpected or duplicate tensor wq"},
        BadIndex{"a file nobody expects",
                 "globals.bin embed 0 64\nother.bin x 0 4\nlayer_00.bin wq 0 64\nlayer_01.bin wq 0 64\n",
                 "unexpected file: other.bin"},
        BadIndex{"a missing tensor", "globals.bin embed 0 64\nlayer_00.bin wq 0 64\n", "missing tensor wq"},
        BadIndex{"a short row",
                 "globals.bin embed 0 64\nlayer_00.bin wq 0\nlayer_01.bin wq 0 64\n",
                 "malformed index row"},
        BadIndex{"a row with more fields",
                 "globals.bin embed 0 64 9\nlayer_00.bin wq 0 64\nlayer_01.bin wq 0 64\n",
                 "malformed index row"},
        BadIndex{"an offset that is not a number",
                 "globals.bin embed abc 64\nlayer_00.bin wq 0 64\nlayer_01.bin wq 0 64\n",
                 "invalid integer"},
        BadIndex{"an offset that overflows",
                 "globals.bin embed 99999999999999999999999 64\nlayer_00.bin wq 0 64\nlayer_01.bin wq 0 64\n",
                 "invalid integer"}));

TEST(MegakernelPackage, AWeightFileOfAnotherSizeThanTheIndexEndsIsRefused) {
    TempPackage dir;
    dir.write("layer_00.bin", std::string(80, 'x'));
    EXPECT_THAT(refusal([&] {
                    load(dir);
                }),
                HasSubstr("size 80 B, the index ends at 64"));
}

TEST(MegakernelPackage, AMissingFileIsRefusedByItsName) {
    {
        TempPackage dir;
        dir.remove("layer_01.bin");
        EXPECT_THAT(refusal([&] {
                        load(dir);
                    }),
                    HasSubstr("missing package file"));
    }
    {
        TempPackage dir;
        dir.remove("npu5010_prefill.elf");
        EXPECT_THAT(refusal([&] {
                        load(dir);
                    }),
                    HasSubstr("no kernel file"));
    }
    {
        TempPackage dir;
        dir.remove("model.json");
        EXPECT_THAT(refusal([&] {
                        load(dir);
                    }),
                    HasSubstr("cannot open"));
    }
    {
        TempPackage dir;
        EXPECT_EQ(refusal([&] {
                      load(dir);
                  }),
                  kNoException)
            << "the control: the complete package loads";
    }
}

TEST(MegakernelPackage, AnEmptyKernelFileIsRefused) {
    TempPackage dir;
    dir.write("npu5010_decode.elf", "");
    EXPECT_THAT(refusal([&] {
                    load(dir);
                }),
                HasSubstr("is empty"));
}

TEST(MegakernelPackage, ANonDirectoryIsRefused) {
    TempPackage dir;
    EXPECT_THAT(refusal([&] {
                    Package(dir.path() / "model.json", DeviceFactory([](const GraphSpec& spec) {
                                return std::make_unique<MockDevice>(spec);
                            }));
                }),
                HasSubstr("is not a package directory"));
}

TEST(MegakernelPackage, ABrokenManifestIsRefusedBeforeTheDeviceExists) {
    TempPackage dir(replaceFirst(fixtureJson(), R"(,"first_kernel_barrier":12)", ""));
    bool deviceCreated = false;
    EXPECT_THAT(refusal([&] {
                    Package(dir.path(), DeviceFactory([&](const GraphSpec& spec) {
                                deviceCreated = true;
                                return std::make_unique<MockDevice>(spec);
                            }));
                }),
                HasSubstr("first_kernel_barrier"));
    EXPECT_FALSE(deviceCreated);
}

TEST(MegakernelPackage, ADeviceThatCannotBeCreatedIsRefused) {
    TempPackage dir;
    EXPECT_THAT(refusal([&] {
                    Package(dir.path(), DeviceFactory([](const GraphSpec&) -> std::unique_ptr<GraphDevice> {
                                return nullptr;
                            }));
                }),
                HasSubstr("no device"));
    EXPECT_THAT(refusal([&] {
                    Package(dir.path(), DeviceFactory([](const GraphSpec&) -> std::unique_ptr<GraphDevice> {
                                OPENVINO_THROW("the NPU is not there");
                            }));
                }),
                HasSubstr("the NPU is not there"));
}

TEST(MegakernelPackage, AKernelWithMoreParametersThanTheDeviceTakesIsRefusedAtLoad) {
    TempPackage dir;
    EXPECT_THAT(refusal([&] {
                    Package(dir.path(), DeviceFactory([](const GraphSpec& spec) {
                                auto device = std::make_unique<MockDevice>(spec);
                                device->maxParams = 3;
                                return device;
                            }));
                }),
                HasSubstr("kernel is launched with"));
}

// ---- the file that names the kind of every layer (package.kinds)

class MegakernelPackageKinds : public ::testing::Test {
protected:
    // The kinds fixture with a layers file of this text.
    std::string loadWith(const std::string& layersFile) {
        const auto json = replaceFirst(kindsFixtureJson(),
                                       R"("globals":"globals.bin",)",
                                       R"("globals":"globals.bin","kinds":"layers.txt",)");
        const TempPackage dir(json, false);
        dir.writeKindsFiles();
        dir.write("layers.txt", layersFile);
        return refusal([&] {
            load(dir);
        });
    }
};

TEST_F(MegakernelPackageKinds, AFileThatSaysWhatTheManifestSaysIsAccepted) {
    EXPECT_EQ(loadWith("A\nB\nA\n"), "<no exception>");
    EXPECT_EQ(loadWith("0 A 0\n1 B 1\n2 A 0\n"), "<no exception>") << "the form with the KV source";
    EXPECT_EQ(loadWith("0 A 0\r\n1 B 1\r\n2 A 0\r\n\r\n"), "<no exception>") << "CRLF and a blank line at the end";
}

TEST_F(MegakernelPackageKinds, AFileThatSaysSomethingElseIsRefused) {
    EXPECT_THAT(loadWith("A\nA\nA\n"), HasSubstr("layer 1 is A, the model expects B"));
    EXPECT_THAT(loadWith("A\nB\n"), HasSubstr("2 layers, the model has 3"));
    EXPECT_THAT(loadWith("0 A 0\n1 B 1\n2 A 2\n"), HasSubstr("takes its KV state from layer 2, the model expects 0"));
    EXPECT_THAT(loadWith("0 A 0\n1 B 1\n5 A 0\n"), HasSubstr("layer 2 is numbered 5"));
    EXPECT_THAT(loadWith("A\nB B\nA\n"), HasSubstr("expected `<kind>` or `<layer> <kind> <kv source>`"));
}

TEST_F(MegakernelPackageKinds, ANonexistentFileIsRefused) {
    const auto json = replaceFirst(kindsFixtureJson(),
                                   R"("globals":"globals.bin",)",
                                   R"("globals":"globals.bin","kinds":"layers.txt",)");
    const TempPackage dir(json, false);
    dir.writeKindsFiles();
    EXPECT_THAT(refusal([&] {
                    load(dir);
                }),
                HasSubstr("cannot open"));
}

TEST_F(MegakernelPackageKinds, AKindIsCalledByItsFileTagInTheFile) {
    const auto json = replaceFirst(
        replaceFirst(kindsFixtureJson(), R"("name":"B","id":2,)", R"("name":"B","id":2,"file_tag":"Bfile",)"),
        R"("globals":"globals.bin",)",
        R"("globals":"globals.bin","kinds":"layers.txt",)");
    const TempPackage dir(json, false);
    dir.writeKindsFiles();
    dir.write("layers.txt", "A\nBfile\nA\n");
    EXPECT_EQ(refusal([&] {
                  load(dir);
              }),
              "<no exception>");
    dir.write("layers.txt", "A\nB\nA\n");
    EXPECT_THAT(refusal([&] {
                    load(dir);
                }),
                HasSubstr("layer 1 is B, the model expects Bfile"));
}

TEST(MegakernelPackage, TheDecodeAltKernelIsCompiledAndItsFileIsRequired) {
    TempPackage dir(decodeAltFixtureJson());
    EXPECT_THAT(refusal([&] {
                    load(dir);
                }),
                HasSubstr("npu5010_decode_alt.elf"));
    dir.write("npu5010_decode_alt.elf", "alt-elf");
    const auto loaded = load(dir);
    EXPECT_EQ(loaded.device->kernels, (std::vector<std::string>{"decode", "prefill", "decode_alt"}));
    EXPECT_EQ(loaded.package->kernel(kDecodeAltKernel)->name(), "decode_alt");
}

TEST(MegakernelPackage, TheLongRopeFileIsRequiredAndHasTheSizeOfItsTable) {
    TempPackage dir(longRopeFixtureJson());
    EXPECT_THAT(refusal([&] {
                    load(dir);
                }),
                HasSubstr("missing package file"));
    dir.write("rope_long.bin", std::string(63, 'x'));
    EXPECT_THAT(refusal([&] {
                    load(dir);
                }),
                HasSubstr("63 B, the table embed is 64"));
    dir.write("rope_long.bin", std::string(64, 'x'));
    const auto loaded = load(dir);
    ASSERT_NE(loaded.package->longRopeTable(), nullptr);
    EXPECT_EQ(static_cast<const char*>(loaded.package->longRopeTable())[63], 'x');
}

}  // namespace
}  // namespace intel_npu::megakernel::test
