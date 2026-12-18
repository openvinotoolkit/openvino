// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Bandwidth of MoE expert loads through WeightReadQueue, against reading inline on the calling thread, into normal
// memory and into GPU USM host memory (skipped without a GPU).
// The tests are disabled because they measure performance; run them with
//   ov_inference_unit_tests --gtest_also_run_disabled_tests --gtest_filter='*WeightReadQueueBandwidth*'
// They read a synthetic weights file by default. OV_WEIGHT_QUEUE_BENCH_MODEL=<openvino_model.xml> reads the weights
// file of a real MoE model instead, with the expert layout taken from the Const layers of the IR. The layers named
// like the regex in OV_WEIGHT_QUEUE_BENCH_EXPERT_NAMES are the expert tensors; its first group is the layer index
// and its second the tensor, gate, up or down. The default matches
// "...layers.<N>.mlp.experts.[ov_]<gate|up|down>_proj".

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
#include <iterator>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <regex>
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
    size_t bytes;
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

// KV cache offloaded to disk as in the slot file of openvino.genai PR #4680: one slot per block of 16 tokens holds
// a 64 byte header and the block of every layer, [L0 K][L0 V][L1 K][L1 V]..., in a 4 KiB aligned stride.
// A K or V block is 16 tokens plus 4 rows of scale and zero point per head channel.
constexpr size_t kv_layers = 32;
constexpr size_t kv_heads = 8;
constexpr size_t kv_head_size = 256;
constexpr size_t kv_block_tokens = 16;
constexpr size_t kv_tokens = 4096;
constexpr size_t kv_header_bytes = 64;
constexpr size_t kv_slot_alignment = 4096;
// Restores measured per precision; the slot file holds the slots of all of them
constexpr size_t kv_restores = 4;

struct KvPrecision {
    std::string name;
    size_t bits;
};
const std::vector<KvPrecision> kv_precisions = {{"int8", 8}, {"int4", 4}};

constexpr size_t kv_payload_bytes(size_t bits) {
    return kv_layers * 2 * (kv_block_tokens * bits / 8 + 4) * kv_heads * kv_head_size;
}

constexpr size_t kv_slot_stride(size_t bits) {
    return (kv_header_bytes + kv_payload_bytes(bits) + kv_slot_alignment - 1) / kv_slot_alignment * kv_slot_alignment;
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

// Value of attribute `name` in the XML start tag `tag`
std::string attribute(const std::string& tag, const std::string& name) {
    const std::string key = " " + name + "=\"";
    const auto begin = tag.find(key);
    if (begin == std::string::npos) {
        return {};
    }
    const auto value = begin + key.size();
    return tag.substr(value, tag.find('"', value) - value);
}

// The expert tensors of every MoE layer of an IR, from the offset, size and shape of their Const layers
std::vector<MoeLayer> read_layout(const std::filesystem::path& xml, const std::string& expert_names) {
    std::ifstream input(xml);
    if (!input) {
        throw std::runtime_error("Cannot open model " + xml.string());
    }
    const std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    const std::regex names(expert_names);
    const std::map<std::string, size_t> tensors = {{"gate", 0}, {"up", 1}, {"down", 2}};
    std::map<size_t, MoeLayer> found;
    std::map<size_t, size_t> counts;
    for (auto at = text.find("<layer "); at != std::string::npos; at = text.find("<layer ", at + 1)) {
        const std::string layer = text.substr(at, text.find('>', at) - at);
        std::smatch match;
        const std::string name = attribute(layer, "name");
        if (attribute(layer, "type") != "Const" || !std::regex_search(name, match, names) || match.size() < 3) {
            continue;
        }
        const auto tensor = tensors.find(match[2].str());
        if (tensor == tensors.end()) {
            throw std::runtime_error("Expert tensor " + name + " is not gate, up or down");
        }
        const auto data_at = text.find("<data ", at);
        const std::string data = text.substr(data_at, text.find('>', data_at) - data_at);
        const size_t experts = std::stoull(attribute(data, "shape"));
        const size_t bytes = std::stoull(attribute(data, "size"));
        if (experts == 0 || bytes % experts != 0) {
            throw std::runtime_error("Expert tensor " + name + " does not hold whole experts");
        }
        auto& moe = found[std::stoull(match[1].str())];
        if (moe.experts != 0 && moe.experts != experts) {
            throw std::runtime_error("Expert tensors of " + name + "'s layer disagree on the expert count");
        }
        moe.experts = experts;
        moe.offset[tensor->second] = std::stoull(attribute(data, "offset"));
        moe.bytes[tensor->second] = bytes / experts;
        ++counts[std::stoull(match[1].str())];
    }
    std::vector<MoeLayer> layers;
    for (const auto& [index, moe] : found) {
        if (counts[index] != 3) {
            throw std::runtime_error("MoE layer " + std::to_string(index) + " lacks a gate, up or down tensor");
        }
        layers.push_back(moe);
    }
    if (layers.empty()) {
        throw std::runtime_error("No expert tensors named like " + expert_names + " in " + xml.string());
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
        if (const auto* model = std::getenv("OV_WEIGHT_QUEUE_BENCH_MODEL")) {
            const auto* names = std::getenv("OV_WEIGHT_QUEUE_BENCH_EXPERT_NAMES");
            s_layers =
                read_layout(model, names ? names : R"(layers\.(\d+)\.mlp\.experts\.(?:ov_)?(gate|up|down)_proj$)");
            s_path = std::filesystem::path(model).replace_extension(".bin");
            s_synthetic = false;
            const auto& first = s_layers.front();
            std::cout << "model layout: " << s_layers.size() << " MoE layers of " << first.experts
                      << " experts, gate/up/down slices of " << first.bytes[0] << "/" << first.bytes[1] << "/"
                      << first.bytes[2] << " bytes, first layer at offsets " << first.offset[0] << "/"
                      << first.offset[1] << "/" << first.offset[2] << std::endl;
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

    // Normal memory, and GPU USM host memory when a GPU is available, both aligned for direct reads
    void make_destinations(size_t bytes) {
        constexpr size_t alignment = WeightFileReader::direct_alignment;
        m_ram.assign(bytes + alignment, 0);
        const auto address = reinterpret_cast<uintptr_t>(m_ram.data());
        m_destinations = {{"ram", m_ram.data() + (alignment - address % alignment) % alignment, bytes}};
        try {
            auto context = m_core.get_default_context("GPU");
            m_usm_host = context.create_host_tensor(ov::element::u8, ov::Shape{bytes});
            m_destinations.push_back({"usm_host", static_cast<char*>(m_usm_host.data()), bytes});
        } catch (const std::exception& error) {
            std::cout << "usm_host: skipped, no GPU host tensor (" << std::string(error.what()).substr(0, 120) << ")"
                      << std::endl;
        }
    }

    // Each range of `step` at a direct_alignment aligned place with room for an in-place read of it
    template <class Capacity>
    static std::vector<size_t> in_place_layout(const Step& step, const Capacity& capacity) {
        constexpr size_t alignment = WeightFileReader::direct_alignment;
        std::vector<size_t> places;
        size_t at = 0;
        for (const auto& range : step) {
            places.push_back(at);
            at += (capacity(range.offset, range.bytes) + alignment - 1) / alignment * alignment;
        }
        return places;
    }

    // Moves the bytes read in place to the back to back layout verify() expects
    static void compact(const Step& step,
                        const std::vector<size_t>& places,
                        const std::vector<size_t>& prefixes,
                        char* dst) {
        size_t at = 0;
        for (size_t i = 0; i < step.size(); ++i) {
            std::memmove(dst + at, dst + places[i] + prefixes[i], step[i].bytes);
            at += step[i].bytes;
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

    // Times `read_step` once per step; reports the median step time and the bandwidth over all steps.
    // `settle`, untimed, brings the bytes read into the layout verify() expects.
    static void measure(const std::filesystem::path& path,
                        const std::string& label,
                        bool cold,
                        const std::vector<Step>& steps,
                        const Destination& destination,
                        const std::function<void(const Step&, char*)>& read_step,
                        const std::function<void(const Step&, char*)>& settle = nullptr) {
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
            std::memset(destination.data, 0, destination.bytes);
            const auto start = std::chrono::steady_clock::now();
            read_step(step, destination.data);
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            if (settle) {
                settle(step, destination.data);
            }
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
    // In DIRECT mode it also reads every range widened to whole blocks, into place without a staging copy.
    // `per_expert` waits for each expert's three slices before submitting the next expert's.
    void compare(const std::string& scenario,
                 const std::vector<Step>& steps,
                 bool per_expert,
                 const std::filesystem::path& path = s_path) {
        size_t max_bytes = 0;
        for (const auto& step : steps) {
            // Room for every range to be widened by up to a block on each side
            max_bytes = std::max(max_bytes, step_bytes(step) + step.size() * 2 * WeightFileReader::direct_alignment);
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
                    if (mode != WeightFileReader::Mode::DIRECT) {
                        continue;
                    }
                    std::vector<size_t> places, prefixes;
                    const auto settle = [&](const Step& step, char* dst) {
                        compact(step, places, prefixes, dst);
                    };
                    measure(
                        path,
                        prefix + "inline in place",
                        cold,
                        steps,
                        destination,
                        [&](const Step& step, char* dst) {
                            places = in_place_layout(step, [&](size_t offset, size_t bytes) {
                                return reader->in_place_capacity(offset, bytes);
                            });
                            prefixes.resize(step.size());
                            for (size_t i = 0; i < step.size(); ++i) {
                                prefixes[i] = reader->read_in_place(dst + places[i], step[i].bytes, step[i].offset);
                            }
                        },
                        settle);
                    for (const size_t depth : queue_depths) {
                        WeightReadQueue queue(path, {mode, depth});
                        measure(
                            path,
                            prefix + "queue " + std::to_string(depth) + " in place",
                            cold,
                            steps,
                            destination,
                            [&](const Step& step, char* dst) {
                                places = in_place_layout(step, [&](size_t offset, size_t bytes) {
                                    return queue.in_place_capacity(offset, bytes);
                                });
                                prefixes.resize(step.size());
                                const size_t group = per_expert ? 3 : step.size();
                                std::vector<WeightReadQueue::Handle> handles;
                                for (size_t first = 0; first < step.size(); first += group) {
                                    handles.clear();
                                    for (size_t i = first; i < std::min(step.size(), first + group); ++i) {
                                        auto read = queue.submit_in_place(dst + places[i],
                                                                          step[i].bytes,
                                                                          step[i].offset,
                                                                          WeightReadQueue::Priority::URGENT);
                                        prefixes[i] = read.prefix;
                                        handles.push_back(std::move(read.handle));
                                    }
                                    for (const auto& handle : handles) {
                                        handle.wait();
                                    }
                                }
                            },
                            settle);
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

// KV cache load: every step restores the 4096 token prefix of one sequence, all its slots, from a synthetic slot file.
// "fresh": the prefix was written into a new store, so its slots are consecutive.
// "reused": the store evicted blocks to make room, so the prefix is at random slots.
// "header+payload": a slot is read as the PR's store does, its header and then its payload.
// "slot": a slot is read as one request, header and payload together.
// The PR's store reads the slots of a restore one after another with buffered I/O: "inline" of "buffered".
TEST_F(WeightReadQueueBandwidth, DISABLED_KvCacheLoad) {
    constexpr size_t blocks = kv_tokens / kv_block_tokens;
    constexpr size_t slots = blocks * kv_restores;
    for (const auto& precision : kv_precisions) {
        const size_t payload = kv_payload_bytes(precision.bits);
        const size_t stride = kv_slot_stride(precision.bits);
        const auto path = temp_file("kv_cache_" + precision.name);
        struct RemoveFile {
            std::filesystem::path path;
            ~RemoveFile() {
                std::error_code error;
                std::filesystem::remove(path, error);
            }
        } remove_file{path};
        write_pattern_file(path, slots * stride);
        std::cout << "kv " << precision.name << ": " << blocks << " slots of " << kv_header_bytes << " + " << payload
                  << " bytes (stride " << stride << ") per restore of " << kv_tokens << " tokens, " << kv_layers
                  << " layers; median restore time and bandwidth over " << kv_restores << " restores" << std::endl;
        std::mt19937 rng(static_cast<unsigned>(precision.bits));
        std::vector<size_t> order(slots);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        std::vector<Step> fresh_split, fresh_slot, reused_split, reused_slot;
        for (size_t restore = 0; restore < kv_restores; ++restore) {
            Step fresh_headers, fresh_slots, reused_headers, reused_slots;
            for (size_t block = 0; block < blocks; ++block) {
                const size_t fresh = (restore * blocks + block) * stride;
                const size_t reused = order[restore * blocks + block] * stride;
                fresh_headers.push_back({fresh, kv_header_bytes});
                fresh_headers.push_back({fresh + kv_header_bytes, payload});
                fresh_slots.push_back({fresh, kv_header_bytes + payload});
                reused_headers.push_back({reused, kv_header_bytes});
                reused_headers.push_back({reused + kv_header_bytes, payload});
                reused_slots.push_back({reused, kv_header_bytes + payload});
            }
            fresh_split.push_back(std::move(fresh_headers));
            fresh_slot.push_back(std::move(fresh_slots));
            reused_split.push_back(std::move(reused_headers));
            reused_slot.push_back(std::move(reused_slots));
        }
        compare("kv " + precision.name + " fresh header+payload", fresh_split, false, path);
        compare("kv " + precision.name + " fresh slot", fresh_slot, false, path);
        compare("kv " + precision.name + " reused header+payload", reused_split, false, path);
        compare("kv " + precision.name + " reused slot", reused_slot, false, path);
    }
}

}  // namespace ov::test
