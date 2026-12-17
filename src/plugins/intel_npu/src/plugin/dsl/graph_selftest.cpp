// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dsl/graph_selftest.hpp"

#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "dsl/graph_launcher.hpp"
#include "kernels/smoke_probe/kernel_smoke_probe.hpp"
#include "openvino/core/except.hpp"

namespace intel_npu::dsl {

namespace {

std::string text(const ov::AnyMap& properties, const char* key, const char* fallback) {
    const auto it = properties.find(key);
    return it == properties.end() ? std::string(fallback) : it->second.as<std::string>();
}

using Clock = std::chrono::steady_clock;

double millis(Clock::time_point from) {
    return std::chrono::duration<double, std::milli>(Clock::now() - from).count();
}

}  // namespace

void graphSelfTest(ov::ICore* core, const ov::AnyMap& properties) {
    std::ifstream file(text(properties, "DSL_SELFTEST_ELF", ""), std::ios::binary);
    const std::vector<std::uint8_t> elf((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    OPENVINO_ASSERT(!elf.empty(), "DSL selftest FAIL: no DSL_SELFTEST_ELF");

    GraphSpec spec;
    spec.deviceKey = text(properties, "DSL_SELFTEST_DEVICE", "5010");
    spec.tiles = std::stoul(text(properties, "DSL_SELFTEST_TILES", "3"));
    spec.shavesPerTile = std::stoul(text(properties, "DSL_SELFTEST_SHAVES", "2"));
    spec.scratchBytes = std::stoull(text(properties, "DSL_SELFTEST_SCRATCH", "1460992"));
    spec.compilerBarriers = static_cast<std::uint32_t>(std::stoul(text(properties, "DSL_SELFTEST_BARRIERS", "0")));
    spec.core = core;

    GraphDevice device(spec);
    auto t = Clock::now();
    auto kernel = device.createKernel("kernel_smoke_probe", elf.data(), elf.size());
    const double compileMs = millis(t);

    const std::uint32_t words = kSmokeWordsPerShave;
    const std::uint32_t count = kSmokeMaxShaves * words;
    auto* config = static_cast<SmokeProbeConfigs*>(device.allocate(sizeof(SmokeProbeConfigs)));
    auto* src = static_cast<std::uint32_t*>(device.allocate(count * sizeof(std::uint32_t)));
    auto* dst = static_cast<std::uint32_t*>(device.allocate(count * sizeof(std::uint32_t)));
    auto* status = static_cast<std::uint32_t*>(device.allocate(kSmokeMaxShaves * sizeof(std::uint32_t)));
    config->words = words;
    for (std::uint32_t i = 0; i < count; ++i) {
        src[i] = i * 2654435761u;
        dst[i] = 0;
    }
    for (std::uint32_t g = 0; g < kSmokeMaxShaves; ++g) {
        status[g] = 0;
    }

    t = Clock::now();
    GraphLaunch launch(device, kernel);
    const double launchMs = millis(t);
    t = Clock::now();
    launch.run({config, src, dst, status});
    const double firstMs = millis(t);

    const std::uint32_t total = status[0] >> 16;
    const std::uint32_t expected = static_cast<std::uint32_t>(spec.tiles * spec.shavesPerTile);
    OPENVINO_ASSERT(total == expected, "DSL selftest FAIL: SHAVE 0 reports ", total, " SHAVEs, expected ", expected);
    for (std::uint32_t g = 0; g < total; ++g) {
        OPENVINO_ASSERT(status[g] == ((total << 16) | (g + 1)), "DSL selftest FAIL: SHAVE ", g, " did not finish");
        for (std::uint32_t i = 0; i < words; ++i) {
            const std::uint32_t k = g * words + i;
            OPENVINO_ASSERT(dst[k] == smokeExpected(src[k], g), "DSL selftest FAIL: SHAVE ", g, " word ", i);
        }
    }

    constexpr int repeats = 50;
    t = Clock::now();
    for (int i = 0; i < repeats; ++i) {
        launch.run({config, src, dst, status});
    }
    const double meanMs = millis(t) / repeats;

    std::cerr << "DSL selftest PASS shaves=" << total << " words=" << words << " compile=" << compileMs
              << " ms launch-context=" << launchMs << " ms first-run=" << firstMs << " ms mean-of-" << repeats << "="
              << meanMs << " ms" << std::endl;
    OPENVINO_THROW("DSL selftest done");
}

}  // namespace intel_npu::dsl
