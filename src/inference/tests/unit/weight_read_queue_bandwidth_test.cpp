// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Bandwidth of MoE expert loads through WeightReadQueue, against reading inline on the calling thread, into normal
// memory and into GPU USM host memory (skipped without a GPU).
// The tests are disabled because they measure performance; run them with
//   ov_inference_unit_tests --gtest_also_run_disabled_tests --gtest_filter='*WeightReadQueueBandwidth*'
// They read a synthetic weights file by default. OV_WEIGHT_QUEUE_BENCH_FILE and OV_WEIGHT_QUEUE_BENCH_LAYOUT select a
// real weights file and its expert layout, one CSV line per MoE layer:
//   layer,experts,gate_offset,gate_bytes,up_offset,up_bytes,down_offset,down_bytes
// where *_offset is the file offset of expert 0 of that tensor and *_bytes the size of one expert's slice.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "openvino/runtime/core.hpp"
#include "openvino/util/weight_read_queue.hpp"

#ifdef __linux__
#    include <fcntl.h>
#    include <unistd.h>
#endif

namespace ov::test {

using ov::util::WeightFileReader;
using ov::util::WeightReadQueue;

namespace {

// Gate, up and down slices of one expert are in three tensors that hold the slices of every expert of the layer
struct MoeLayer {
    size_t experts;
    std::array<size_t, 3> offset;
    std::array<size_t, 3> bytes;
};

struct Range {
    size_t offset;
    size_t bytes;
};

// One measured step: ranges read back to back into the destination
using Step = std::vector<Range>;

struct Destination {
    std::string name;
    char* data;
};

// The synthetic file is shaped like an int4 MoE model with 512 KiB expert slices
constexpr size_t synthetic_layers = 4;
constexpr size_t synthetic_experts = 64;
constexpr size_t synthetic_slice = 512 * 1024;
constexpr size_t tokens = 4;
const std::vector<size_t> decode_experts = {2, 4, 8, 12, 16};
const std::vector<size_t> queue_depths = {4, 8, 16};
// Speculative decoding verifies several draft tokens in one inference; each routes this many experts per layer
constexpr size_t routed_experts = 16;
const std::vector<size_t> verified_tokens = {2, 3, 4};

// KV cache offloaded to disk in blocks of 16 tokens of K or V, plus 4 rows of scale and zero point per head channel
constexpr size_t kv_layers = 32;
constexpr size_t kv_heads = 8;
constexpr size_t kv_head_size = 256;
constexpr size_t kv_block_tokens = 16;
constexpr size_t kv_tokens = 4096;
// Block pool slots per needed block, to place the blocks of the sequence at random slots
constexpr size_t kv_pool_factor = 4;

struct KvPrecision {
    std::string name;
    size_t bits;
};
const std::vector<KvPrecision> kv_precisions = {{"int8", 8}, {"int4", 4}};

constexpr size_t kv_block_bytes(size_t bits) {
    return (kv_block_tokens * bits / 8 + 4) * kv_heads * kv_head_size;
}

char pattern(size_t index) {
    return static_cast<char>(index % 251u);
}

void write_pattern_file(const std::filesystem::path& path, size_t bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    std::vector<char> block(1 << 20);
    for (size_t written = 0; written < bytes; written += block.size()) {
        const size_t size = std::min(block.size(), bytes - written);
        for (size_t i = 0; i < size; ++i) {
            block[i] = pattern(written + i);
        }
        output.write(block.data(), static_cast<std::streamsize>(size));
    }
}

std::filesystem::path temp_file(const std::string& name) {
    return std::filesystem::temp_directory_path() /
           (name + "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin");
}

std::vector<MoeLayer> read_layout(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Cannot open expert layout " + path);
    }
    std::vector<MoeLayer> layers;
    for (std::string line; std::getline(input, line);) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::vector<size_t> values;
        std::stringstream fields(line);
        for (std::string field; std::getline(fields, field, ',');) {
            values.push_back(std::stoull(field));
        }
        if (values.size() != 8) {
            throw std::runtime_error("Bad expert layout line: " + line);
        }
        layers.push_back({values[1], {values[2], values[4], values[6]}, {values[3], values[5], values[7]}});
    }
    return layers;
}

bool evict_from_page_cache(const std::filesystem::path& path) {
#ifdef __linux__
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return false;
    }
    const bool evicted = ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) == 0;
    ::close(fd);
    return evicted;
#else
    return false;
#endif
}

std::string mode_name(WeightFileReader::Mode mode) {
    return mode == WeightFileReader::Mode::DIRECT ? "direct" : "buffered";
}

size_t step_bytes(const Step& step) {
    size_t bytes = 0;
    for (const auto& range : step) {
        bytes += range.bytes;
    }
    return bytes;
}

Step expert_ranges(const MoeLayer& layer, const std::vector<size_t>& experts) {
    Step step;
    for (const auto expert : experts) {
        for (size_t tensor = 0; tensor < 3; ++tensor) {
            step.push_back({layer.offset[tensor] + expert * layer.bytes[tensor], layer.bytes[tensor]});
        }
    }
    return step;
}

}  // namespace

class WeightReadQueueBandwidth : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        const auto* file = std::getenv("OV_WEIGHT_QUEUE_BENCH_FILE");
        const auto* layout = std::getenv("OV_WEIGHT_QUEUE_BENCH_LAYOUT");
        if (file && layout) {
            s_path = file;
            s_layers = read_layout(layout);
            s_synthetic = false;
            return;
        }
        // No test is running in SetUpTestSuite, so the name can't come from generateTestFilePrefix()
        s_path = temp_file("weight_queue_bandwidth");
        s_synthetic = true;
        s_layers.clear();
        size_t offset = 0;
        for (size_t layer = 0; layer < synthetic_layers; ++layer) {
            MoeLayer moe{synthetic_experts, {}, {synthetic_slice, synthetic_slice, synthetic_slice}};
            for (size_t tensor = 0; tensor < 3; ++tensor) {
                moe.offset[tensor] = offset;
                offset += synthetic_experts * synthetic_slice;
            }
            s_layers.push_back(moe);
        }
        write_pattern_file(s_path, offset);
    }

    static void TearDownTestSuite() {
        if (s_synthetic) {
            std::filesystem::remove(s_path);
        }
    }

    // Normal memory, and GPU USM host memory when a GPU is available
    void make_destinations(size_t bytes) {
        m_ram.assign(bytes, 0);
        m_destinations = {{"ram", m_ram.data()}};
        try {
            auto context = m_core.get_default_context("GPU");
            m_usm_host = context.create_host_tensor(ov::element::u8, ov::Shape{bytes});
            m_destinations.push_back({"usm_host", static_cast<char*>(m_usm_host.data())});
        } catch (const std::exception& error) {
            std::cout << "usm_host: skipped, no GPU host tensor (" << std::string(error.what()).substr(0, 120) << ")"
                      << std::endl;
        }
    }

    // Compares every range in `dst` with an untimed buffered read of the same file bytes
    static void verify(const std::filesystem::path& path, const Step& step, const char* dst) {
        std::vector<char> expected;
        for (const auto& range : step) {
            expected.resize(range.bytes);
            reference(path).read(expected.data(), range.bytes, range.offset);
            if (std::memcmp(expected.data(), dst, range.bytes) != 0) {
                const auto mismatch = std::mismatch(expected.begin(), expected.end(), dst);
                FAIL() << "Wrong bytes at file offset " << range.offset + (mismatch.first - expected.begin());
            }
            dst += range.bytes;
        }
    }

    static WeightFileReader& reference(const std::filesystem::path& path) {
        static std::map<std::filesystem::path, std::unique_ptr<WeightFileReader>> readers;
        auto& reader = readers[path];
        if (!reader) {
            reader = std::make_unique<WeightFileReader>(path, WeightFileReader::Mode::BUFFERED);
        }
        return *reader;
    }

    // Brings every range of `steps` into the page cache, so each warm measurement starts from the same state
    static void preload(const std::filesystem::path& path, const std::vector<Step>& steps) {
        std::vector<char> scratch;
        for (const auto& step : steps) {
            for (const auto& range : step) {
                scratch.resize(range.bytes);
                reference(path).read(scratch.data(), range.bytes, range.offset);
            }
        }
    }

    // Times `read_step` once per step; reports the median step time and the bandwidth over all steps
    static void measure(const std::filesystem::path& path,
                        const std::string& label,
                        bool cold,
                        const std::vector<Step>& steps,
                        const Destination& destination,
                        const std::function<void(const Step&, char*)>& read_step) {
        if (!cold) {
            preload(path, steps);
        }
        std::vector<double> step_ms;
        double total_seconds = 0;
        size_t total_bytes = 0;
        for (const auto& step : steps) {
            if (cold) {
                evict_from_page_cache(path);
            }
            std::memset(destination.data, 0, step_bytes(step));
            const auto start = std::chrono::steady_clock::now();
            read_step(step, destination.data);
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            verify(path, step, destination.data);
            if (::testing::Test::HasFatalFailure()) {
                return;
            }
            step_ms.push_back(seconds * 1e3);
            total_seconds += seconds;
            total_bytes += step_bytes(step);
        }
        std::sort(step_ms.begin(), step_ms.end());
        std::cout << std::left << std::setw(56) << label << std::right << std::fixed << std::setprecision(2)
                  << std::setw(10) << step_ms[step_ms.size() / 2] << " ms" << std::setw(9)
                  << total_bytes / total_seconds / (1 << 30) << " GiB/s" << std::endl;
    }

    // Runs `steps` inline and through queues of every depth, into every destination, in each mode and cache state.
    // `per_expert` waits for each expert's three slices before submitting the next expert's.
    void compare(const std::string& scenario,
                 const std::vector<Step>& steps,
                 bool per_expert,
                 const std::filesystem::path& path = s_path) {
        size_t max_bytes = 0;
        for (const auto& step : steps) {
            max_bytes = std::max(max_bytes, step_bytes(step));
        }
        make_destinations(max_bytes);
        for (const auto mode : {WeightFileReader::Mode::BUFFERED, WeightFileReader::Mode::DIRECT}) {
            std::unique_ptr<WeightFileReader> reader;
            try {
                reader = std::make_unique<WeightFileReader>(path, mode);
            } catch (const std::runtime_error&) {
                std::cout << mode_name(mode) << ": not supported for this file" << std::endl;
                continue;
            }
            const auto caches =
                mode == WeightFileReader::Mode::DIRECT ? std::vector<bool>{true} : std::vector<bool>{false, true};
            for (const bool cold : caches) {
                if (cold && !evict_from_page_cache(path)) {
                    continue;
                }
                for (const auto& destination : m_destinations) {
                    const std::string prefix =
                        scenario + " " + mode_name(mode) + (cold ? " cold " : " warm ") + destination.name + " ";
                    measure(path, prefix + "inline", cold, steps, destination, [&](const Step& step, char* dst) {
                        for (const auto& range : step) {
                            reader->read(dst, range.bytes, range.offset);
                            dst += range.bytes;
                        }
                    });
                    for (const size_t depth : queue_depths) {
                        WeightReadQueue queue(path, {mode, depth});
                        measure(path,
                                prefix + "queue " + std::to_string(depth),
                                cold,
                                steps,
                                destination,
                                [&](const Step& step, char* dst) {
                                    const size_t group = per_expert ? 3 : step.size();
                                    std::vector<WeightReadQueue::Handle> handles;
                                    for (size_t first = 0; first < step.size(); first += group) {
                                        handles.clear();
                                        for (size_t i = first; i < std::min(step.size(), first + group); ++i) {
                                            handles.push_back(queue.submit(dst,
                                                                           step[i].bytes,
                                                                           step[i].offset,
                                                                           WeightReadQueue::Priority::URGENT));
                                            dst += step[i].bytes;
                                        }
                                        for (const auto& handle : handles) {
                                            handle.wait();
                                        }
                                    }
                                });
                    }
                }
            }
        }
    }

    static inline std::filesystem::path s_path;
    static inline std::vector<MoeLayer> s_layers;
    static inline bool s_synthetic = true;

    ov::Core m_core;
    std::vector<char> m_ram;
    ov::Tensor m_usm_host;
    std::vector<Destination> m_destinations;
};

// Decode: every step loads the slices of N random experts of one layer at once, the token's demand wave for that layer
TEST_F(WeightReadQueueBandwidth, DISABLED_DecodeWave) {
    std::cout << "file " << s_path << (s_synthetic ? " (synthetic)" : "") << ", " << s_layers.size() << " layers, "
              << tokens << " tokens; median step time and bandwidth over all steps" << std::endl;
    for (const size_t count : decode_experts) {
        std::mt19937 rng(static_cast<unsigned>(count));
        std::vector<Step> steps;
        for (size_t token = 0; token < tokens; ++token) {
            for (const auto& layer : s_layers) {
                std::vector<size_t> experts(layer.experts);
                std::iota(experts.begin(), experts.end(), 0);
                std::shuffle(experts.begin(), experts.end(), rng);
                experts.resize(std::min(count, experts.size()));
                steps.push_back(expert_ranges(layer, experts));
            }
        }
        compare("decode " + std::to_string(count) + " experts", steps, false);
    }
}

// Prefill: every expert of a layer is loaded one at a time, its three slices submitted together and waited for
TEST_F(WeightReadQueueBandwidth, DISABLED_PrefillPerExpert) {
    std::cout << "file " << s_path << (s_synthetic ? " (synthetic)" : "") << ", " << s_layers.size()
              << " layers, all experts per layer; median layer time and bandwidth over all layers" << std::endl;
    std::vector<Step> steps;
    for (const auto& layer : s_layers) {
        std::vector<size_t> experts(layer.experts);
        std::iota(experts.begin(), experts.end(), 0);
        steps.push_back(expert_ranges(layer, experts));
    }
    compare("prefill", steps, true);
}

// Speculative decoding: one step loads, at once, the experts that K verified tokens route to in one layer.
// "union": every token routes independently, an expert shared by tokens is loaded once.
// "distinct": the worst case, no expert is shared, so K * 16 experts are loaded.
TEST_F(WeightReadQueueBandwidth, DISABLED_SpeculativeVerify) {
    std::cout << "file " << s_path << (s_synthetic ? " (synthetic)" : "") << ", " << s_layers.size() << " layers, "
              << tokens << " inferences, " << routed_experts
              << " experts per token; median step time and bandwidth over all steps" << std::endl;
    for (const size_t verified : verified_tokens) {
        for (const bool distinct : {false, true}) {
            std::mt19937 rng(static_cast<unsigned>(verified * 2 + distinct));
            std::vector<Step> steps;
            size_t loaded = 0;
            for (size_t inference = 0; inference < tokens; ++inference) {
                for (const auto& layer : s_layers) {
                    std::vector<size_t> all(layer.experts);
                    std::iota(all.begin(), all.end(), 0);
                    std::vector<size_t> experts;
                    if (distinct) {
                        std::shuffle(all.begin(), all.end(), rng);
                        experts.assign(all.begin(), all.begin() + std::min(verified * routed_experts, all.size()));
                    } else {
                        std::vector<bool> used(layer.experts, false);
                        for (size_t token = 0; token < verified; ++token) {
                            std::shuffle(all.begin(), all.end(), rng);
                            for (size_t i = 0; i < std::min(routed_experts, all.size()); ++i) {
                                if (!used[all[i]]) {
                                    used[all[i]] = true;
                                    experts.push_back(all[i]);
                                }
                            }
                        }
                    }
                    loaded += experts.size();
                    steps.push_back(expert_ranges(layer, experts));
                }
            }
            const std::string scenario =
                "verify " + std::to_string(verified) + " tokens " + (distinct ? "distinct" : "union");
            std::cout << scenario << ": " << std::fixed << std::setprecision(1)
                      << static_cast<double>(loaded) / steps.size() << " experts per step" << std::endl;
            compare(scenario, steps, false);
        }
    }
}

// KV cache load: every step loads the K and V blocks of one layer for the whole sequence from a synthetic block pool.
// "contiguous": the sequence's blocks are adjacent in the pool, read one block at a time.
// "scattered": the blocks are at random pool slots, as in a paged cache.
// "coalesced": the contiguous blocks of K and of V are each read as one request.
//
// Measured on a 6 GiB/s NVMe (fio peak), 4096 tokens, 8 heads of 256, 40 KiB int8 / 24 KiB int4 blocks,
// GiB/s from the SSD into USM host memory as inline / queue 8 / queue 16:
//                        buffered cold       direct
//   int8 contiguous      1.59/2.12/2.57      1.38/3.64/5.40
//   int8 scattered       0.50/2.77/3.23      0.57/3.32/4.61
//   int8 coalesced       2.86/4.59/4.58      5.00/5.80/5.33
//   int4 contiguous      1.61/1.55/2.06      1.11/2.61/4.45
//   int4 scattered       0.39/2.23/2.69      0.44/2.46/3.84
//   int4 coalesced       2.58/4.59/4.34      4.91/5.17/4.97
// All 32 layers from the SSD take about 105 ms (int8) / 71 ms (int4) coalesced, 135 / 97 ms scattered.
// With 8 heads of 32 (5 KiB blocks, not 4 KiB aligned) every per-block layout stays below 1.3 GiB/s.
// So KV offloaded to disk should be placed and read as follows:
// - each layer's K and its V in their own contiguous runs, or in 4 KiB aligned extents of 16 or more blocks;
// - adjacent blocks merged into one request;
// - read with direct I/O, through a queue 16 deep when blocks are read one at a time.
TEST_F(WeightReadQueueBandwidth, DISABLED_KvCacheLoad) {
    constexpr size_t blocks = kv_tokens / kv_block_tokens;
    constexpr size_t slots = blocks * kv_pool_factor;
    for (const auto& precision : kv_precisions) {
        const size_t block_bytes = kv_block_bytes(precision.bits);
        const auto path = temp_file("kv_cache_" + precision.name);
        struct RemoveFile {
            std::filesystem::path path;
            ~RemoveFile() {
                std::error_code error;
                std::filesystem::remove(path, error);
            }
        } remove_file{path};
        write_pattern_file(path, kv_layers * 2 * slots * block_bytes);
        std::cout << "kv " << precision.name << ": " << kv_layers << " layers, " << blocks << " blocks of "
                  << block_bytes << " bytes for K and for V per layer (" << 2 * blocks * block_bytes / 1024
                  << " KiB per layer)" << "; median layer time and bandwidth over all layers" << std::endl;
        const auto slot_offset = [&](size_t layer, size_t kv, size_t slot) {
            return ((layer * 2 + kv) * slots + slot) * block_bytes;
        };
        std::mt19937 rng(static_cast<unsigned>(precision.bits));
        std::vector<Step> contiguous, scattered, coalesced;
        for (size_t layer = 0; layer < kv_layers; ++layer) {
            Step adjacent, random, merged;
            for (size_t kv = 0; kv < 2; ++kv) {
                std::vector<size_t> order(slots);
                std::iota(order.begin(), order.end(), 0);
                std::shuffle(order.begin(), order.end(), rng);
                for (size_t block = 0; block < blocks; ++block) {
                    adjacent.push_back({slot_offset(layer, kv, block), block_bytes});
                    random.push_back({slot_offset(layer, kv, order[block]), block_bytes});
                }
                merged.push_back({slot_offset(layer, kv, 0), blocks * block_bytes});
            }
            contiguous.push_back(std::move(adjacent));
            scattered.push_back(std::move(random));
            coalesced.push_back(std::move(merged));
        }
        compare("kv " + precision.name + " contiguous", contiguous, false, path);
        compare("kv " + precision.name + " scattered", scattered, false, path);
        compare("kv " + precision.name + " coalesced", coalesced, false, path);
    }
}

}  // namespace ov::test
