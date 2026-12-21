// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// A package of the megakernel path written to a temporary directory, and a device that keeps its memory on the host:
// the Package, the Session and the kernel contract run on them with no NPU.

#pragma once

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "megakernel/device/graph_device.hpp"
#include "megakernel/package/package.hpp"
#include "megakernel/session.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/type/float16.hpp"

namespace intel_npu::megakernel::test {

// What the fixture package below states; the tests compare against these.
constexpr std::uint32_t kLayers = 2;
constexpr std::uint32_t kVocab = 8;
constexpr std::uint32_t kMaxSeq = 16;
constexpr std::uint32_t kPage = 4;            // positions per KV page
constexpr std::uint32_t kMaxPages = 4;        // kMaxSeq / kPage
constexpr std::uint32_t kPageBytes = 32;      // 16 of K, 16 of V
constexpr std::uint32_t kPrefillTokens = 16;  // the token buffer of the prefill kernel: kMaxSeq
constexpr std::uint32_t kWorkers = 2;
constexpr std::uint32_t kStatusOk = 1;
constexpr std::uint32_t kSlotWords = 4;  // status slot_bytes / 4
constexpr std::uint32_t kConfigWords = 8;
constexpr std::uint32_t kTableWords = 10;  // 2 rows of (kind id, wq lo, wq hi, kv lo, kv hi)
constexpr std::uint32_t kKindId = 7;
constexpr std::uint32_t kFirstKernelBarrier = 12;
constexpr std::uint32_t kWeightBytes = 64;
// The config words of both kernels: n_layers, position, token (decode) or n_tokens (prefill), want_logits (decode),
// mode
constexpr std::size_t kNLayersWord = 0, kPositionWord = 1, kTokenWord = 2, kNTokensWord = 2, kWantLogitsWord = 3,
                      kModeWord = 4;

// A step whose logits the test does not look at. A package whose prefill only fills the state still runs its last
// token through decode, as in production.
inline void runStep(Session& session, const StepInput& input, std::size_t n, std::size_t pos) {
    std::vector<float> logits(kVocab);
    session.eval(input, n, pos, logits.data());
}

// model.json of a package of kLayers layers with one weight (wq) and one paged state (kv) each, a decode and a prefill
// kernel. The text is formatted so that the tests can edit one field by its exact spelling.
inline std::string fixtureJson() {
    return R"({"format":"npudsl-model","version":2,"name":"tiny","arch":"tiny","target":{"device_key":"5010",)"
           R"("tiles":1,"shaves_per_tile":2,"workers":2,"cmx_free_at_entry":1000,"cmx_budget_bytes":65536,)"
           R"("first_kernel_barrier":12},"status":{"slot_bytes":16,"ok":1,"profile_bytes":0,"trace_bytes":0},)"
           R"("limits":{"vocab":8,"max_seq":16,"max_tokens":16},"resources":[{"type":"weight","file":"layer_00.bin",)"
           R"("tensor":"wq","bytes":64},{"type":"page_directory","name":"kv@0","pool":"kv","bytes":32},)"
           R"({"type":"weight","file":"layer_01.bin","tensor":"wq","bytes":64},{"type":"page_directory","name":"kv@1",)"
           R"("pool":"kv","bytes":32}],"pools":{"kv":{"page":4,"max_pages":4,"k_bytes":16,"v_bytes":16}},)"
           R"("tables":{"table":{"words":10,"init":[[0,7],[5,7]],"addresses":[[1,0],[3,1],[6,2],[8,3]]}},)"
           R"("kernels":{"decode":{"name":"decode","config_bytes":32,"config":[{"name":"n_layers","offset":0,)"
           R"("bytes":4,"value":2},{"name":"position","offset":4,"bytes":4,"bind":"position"},{"name":"token",)"
           R"("offset":8,"bytes":4,"bind":"token"},{"name":"want_logits","offset":12,"bytes":4,"bind":"want_logits"},)"
           R"({"name":"mode","offset":16,"bytes":4,"value":1}],"params":[{"name":"table","role":"table","bytes":40},)"
           R"({"name":"embed","role":"global","bytes":64},{"name":"scr","role":"scratch","bytes":128},)"
           R"({"name":"logits","role":"io","bind":"logits","dtype":"f32","bytes":32}]},"prefill":{"name":"prefill",)"
           R"("config_bytes":32,"config":[{"name":"n_layers","offset":0,"bytes":4,"value":2},{"name":"position",)"
           R"("offset":4,"bytes":4,"bind":"position"},{"name":"n_tokens","offset":8,"bytes":4,"bind":"n_tokens"},)"
           R"({"name":"mode","offset":16,"bytes":4,"value":2}],"params":[{"name":"table","role":"table","bytes":40},)"
           R"({"name":"embed","role":"global","bytes":64},{"name":"scr","role":"scratch","bytes":128},{"name":"ids",)"
           R"("role":"io","bind":"input:input_ids","dtype":"u32","bytes":64},{"name":"logits","role":"io","bind":"logits",)"
           R"("dtype":"f32","bytes":32}]}},"package":{"index":"index.txt","globals":"globals.bin","alignment":64,)"
           R"("layers":["layer_00.bin","layer_01.bin"]}})";
}

// What the kinds fixture below states.
constexpr std::uint32_t kKindsLayers = 3;  // kinds A, B, A
constexpr std::uint32_t kTableAWords = 5;  // header, wq (2 words), k (2 words)
constexpr std::uint32_t kTableBWords = 7;  // header, wq, nb, k (2 words each)

// model.json of a package whose layers are of two kinds (A, B) with a layer table each, a state that is not paged (k)
// of another size in each kind, a layer that uses the state of an earlier one (layer 2 uses layer 0's k), a `ones`
// parameter, and the pipeline options: the prefill kernel only fills the state, the logits are soft-capped, k is a
// ring.
inline std::string kindsFixtureJson() {
    return R"({"format":"npudsl-model","version":2,"name":"kinds","arch":"kinds","target":{"device_key":"5010",)"
           R"("tiles":1,"shaves_per_tile":2,"workers":2,"cmx_free_at_entry":1000,"cmx_budget_bytes":65536,)"
           R"("first_kernel_barrier":12},"status":{"slot_bytes":16,"ok":1,"cmx_error":3,"profile_bytes":0,)"
           R"("trace_bytes":0},"limits":{"vocab":8,"max_seq":16,"max_tokens":16},"resources":[{"type":"weight",)"
           R"("file":"layer_00.bin","tensor":"wq","bytes":64},{"type":"state","name":"k@0","bytes":16,"rewind":"ring",)"
           R"("ring":{"length":8,"window":4}},{"type":"weight","file":"layer_01.bin","tensor":"wq","bytes":64},)"
           R"({"type":"weight","file":"layer_01.bin","tensor":"nb","bytes":16},{"type":"state","name":"k@1",)"
           R"("bytes":32,"rewind":"ring","ring":{"length":8,"window":4}},{"type":"weight","file":"layer_02.bin",)"
           R"("tensor":"wq","bytes":64}],"pools":{},"tables":{"tabA":{"words":10,"init":[],"addresses":[[1,0],[3,1],)"
           R"([6,5],[8,1]]},"tabB":{"words":7,"init":[],"addresses":[[1,2],[3,3],[5,4]]}},"pipeline":{"type":"llm",)"
           R"("prefill_kv_only":true},"kernels":{"decode":{"name":"decode","config_bytes":32,)"
           R"("config":[{"name":"n_layers","offset":0,"bytes":4,"value":3},{"name":"position","offset":4,"bytes":4,)"
           R"("bind":"position"},{"name":"token","offset":8,"bytes":4,"bind":"token"},{"name":"want_logits",)"
           R"("offset":12,"bytes":4,"bind":"want_logits"},{"name":"mode","offset":16,"bytes":4,"value":1}],)"
           R"("params":[{"name":"tabA","role":"table","bytes":40},{"name":"tabB","role":"table","bytes":28},)"
           R"({"name":"embed","role":"global","bytes":64},{"name":"scr","role":"scratch","bytes":128},{"name":"ones",)"
           R"("role":"const","bytes":8,"fill_u16":15360},{"name":"logits","role":"io","bind":"logits","dtype":"f32",)"
           R"("bytes":32}]},"prefill":{"name":"prefill","config_bytes":32,"config":[{"name":"n_layers","offset":0,)"
           R"("bytes":4,"value":3},{"name":"position","offset":4,"bytes":4,"bind":"position"},{"name":"n_tokens",)"
           R"("offset":8,"bytes":4,"bind":"n_tokens"},{"name":"want_logits","offset":12,"bytes":4,)"
           R"("bind":"want_logits"},{"name":"mode","offset":16,"bytes":4,"value":2}],"params":[{"name":"tabA",)"
           R"("role":"table","bytes":40},{"name":"tabB","role":"table","bytes":28},{"name":"embed","role":"global",)"
           R"("bytes":64},{"name":"ids","role":"io","bind":"input:input_ids","dtype":"u32","bytes":64},{"name":"scr",)"
           R"("role":"scratch","bytes":128},{"name":"ones","role":"const","bytes":8,"fill_u16":15360},)"
           R"({"name":"logits","role":"io","bind":"logits","dtype":"f32","bytes":32}]}},)"
           R"("package":{"index":"index.txt","globals":"globals.bin","alignment":64,"layers":["layer_00.bin",)"
           R"("layer_01.bin","layer_02.bin"]}})";
}

// `text` with the first `from` replaced by `to`; throws when `from` is not there (the fixture changed).
inline std::string replaceFirst(std::string text, const std::string& from, const std::string& to) {
    const auto at = text.find(from);
    if (at == std::string::npos) {
        throw std::logic_error("the fixture has no \"" + from + "\"");
    }
    return text.replace(at, from.size(), to);
}

// The one-table fixture with a second kind, L2, that shares the id of L, has its own header word and is called L in the
// package's kinds file; layer 1 is of kind L2.
inline std::string headerKindFixtureJson() {
    return R"({"format":"npudsl-model","version":2,"name":"tiny","arch":"tiny","target":{"device_key":"5010",)"
           R"("tiles":1,"shaves_per_tile":2,"workers":2,"cmx_free_at_entry":1000,"cmx_budget_bytes":65536,)"
           R"("first_kernel_barrier":12},"status":{"slot_bytes":16,"ok":1,"profile_bytes":0,"trace_bytes":0},)"
           R"("limits":{"vocab":8,"max_seq":16,"max_tokens":16},"resources":[{"type":"weight","file":"layer_00.bin",)"
           R"("tensor":"wq","bytes":64},{"type":"page_directory","name":"kv@0","pool":"kv","bytes":32},)"
           R"({"type":"weight","file":"layer_01.bin","tensor":"wq","bytes":64},{"type":"page_directory","name":"kv@1",)"
           R"("pool":"kv","bytes":32}],"pools":{"kv":{"page":4,"max_pages":4,"k_bytes":16,"v_bytes":16}},)"
           R"("tables":{"table":{"words":10,"init":[[0,7],[5,9]],"addresses":[[1,0],[3,1],[6,2],[8,3]]}},)"
           R"("kernels":{"decode":{"name":"decode","config_bytes":32,"config":[{"name":"n_layers","offset":0,)"
           R"("bytes":4,"value":2},{"name":"position","offset":4,"bytes":4,"bind":"position"},{"name":"token",)"
           R"("offset":8,"bytes":4,"bind":"token"},{"name":"want_logits","offset":12,"bytes":4,"bind":"want_logits"},)"
           R"({"name":"mode","offset":16,"bytes":4,"value":1}],"params":[{"name":"table","role":"table","bytes":40},)"
           R"({"name":"embed","role":"global","bytes":64},{"name":"scr","role":"scratch","bytes":128},)"
           R"({"name":"logits","role":"io","bind":"logits","dtype":"f32","bytes":32}]},"prefill":{"name":"prefill",)"
           R"("config_bytes":32,"config":[{"name":"n_layers","offset":0,"bytes":4,"value":2},{"name":"position",)"
           R"("offset":4,"bytes":4,"bind":"position"},{"name":"n_tokens","offset":8,"bytes":4,"bind":"n_tokens"},)"
           R"({"name":"mode","offset":16,"bytes":4,"value":2}],"params":[{"name":"table","role":"table","bytes":40},)"
           R"({"name":"embed","role":"global","bytes":64},{"name":"scr","role":"scratch","bytes":128},{"name":"ids",)"
           R"("role":"io","bind":"input:input_ids","dtype":"u32","bytes":64},{"name":"logits","role":"io","bind":"logits",)"
           R"("dtype":"f32","bytes":32}]}},"package":{"index":"index.txt","globals":"globals.bin","alignment":64,)"
           R"("layers":["layer_00.bin","layer_01.bin"]}})";
}

// The one-table fixture with pipeline.long_rope: from position 6 on the global embed is the file rope_long.bin.
inline std::string longRopeFixtureJson() {
    return replaceFirst(
        fixtureJson(),
        R"("kernels":{)",
        R"("pipeline":{"type":"llm","long_rope":{"from":6,"table":"embed","file":"rope_long.bin"}},"kernels":{)");
}

// The one-table fixture with a third kernel, decode_alt (the decode kernel under another name), that decode steps from
// position 8 on run.
inline std::string decodeAltFixtureJson(std::string json = fixtureJson()) {
    const auto begin = json.find(R"("decode":{)");
    const auto end = json.find(R"(,"prefill":{)");
    if (begin == std::string::npos || end == std::string::npos) {
        throw std::logic_error("the fixture has no decode and prefill kernels");
    }
    auto alt = json.substr(begin, end - begin);
    alt = replaceFirst(alt, R"("decode":{"name":"decode")", R"("alt":{"name":"decode_alt")");
    json.insert(end, "," + alt);
    return replaceFirst(json,
                        R"("kernels":{)",
                        R"("pipeline":{"type":"llm","decode_alt":{"stage":"alt","from":8}},"kernels":{)");
}

// The kinds fixture with k a paged column in both kinds (the pages of kPage x kMaxPages, as in the first fixture) and
// no ring: layers 0 (A) and 1 (B) own a page directory, layer 2 uses that of layer 0.
inline std::string pagedKindsFixtureJson() {
    return R"({"format":"npudsl-model","version":2,"name":"kinds","arch":"kinds","target":{"device_key":"5010",)"
           R"("tiles":1,"shaves_per_tile":2,"workers":2,"cmx_free_at_entry":1000,"cmx_budget_bytes":65536,)"
           R"("first_kernel_barrier":12},"status":{"slot_bytes":16,"ok":1,"cmx_error":3,"profile_bytes":0,)"
           R"("trace_bytes":0},"limits":{"vocab":8,"max_seq":16,"max_tokens":16},"resources":[{"type":"weight",)"
           R"("file":"layer_00.bin","tensor":"wq","bytes":64},{"type":"page_directory","name":"k@0","pool":"kv",)"
           R"("bytes":32},{"type":"weight","file":"layer_01.bin","tensor":"wq","bytes":64},{"type":"weight",)"
           R"("file":"layer_01.bin","tensor":"nb","bytes":16},{"type":"page_directory","name":"k@1","pool":"kv",)"
           R"("bytes":32},{"type":"weight","file":"layer_02.bin","tensor":"wq","bytes":64}],"pools":{"kv":{"page":4,)"
           R"("max_pages":4,"k_bytes":16,"v_bytes":16}},"tables":{"tabA":{"words":10,"init":[],"addresses":[[1,0],[3,)"
           R"(1],[6,5],[8,1]]},"tabB":{"words":7,"init":[],"addresses":[[1,2],[3,3],[5,4]]}},"pipeline":{"type":"llm",)"
           R"("prefill_kv_only":true},"kernels":{"decode":{"name":"decode","config_bytes":32,)"
           R"("config":[{"name":"n_layers","offset":0,"bytes":4,"value":3},{"name":"position","offset":4,"bytes":4,)"
           R"("bind":"position"},{"name":"token","offset":8,"bytes":4,"bind":"token"},{"name":"want_logits",)"
           R"("offset":12,"bytes":4,"bind":"want_logits"},{"name":"mode","offset":16,"bytes":4,"value":1}],)"
           R"("params":[{"name":"tabA","role":"table","bytes":40},{"name":"tabB","role":"table","bytes":28},)"
           R"({"name":"embed","role":"global","bytes":64},{"name":"scr","role":"scratch","bytes":128},{"name":"ones",)"
           R"("role":"const","bytes":8,"fill_u16":15360},{"name":"logits","role":"io","bind":"logits","dtype":"f32",)"
           R"("bytes":32}]},"prefill":{"name":"prefill","config_bytes":32,"config":[{"name":"n_layers","offset":0,)"
           R"("bytes":4,"value":3},{"name":"position","offset":4,"bytes":4,"bind":"position"},{"name":"n_tokens",)"
           R"("offset":8,"bytes":4,"bind":"n_tokens"},{"name":"want_logits","offset":12,"bytes":4,)"
           R"("bind":"want_logits"},{"name":"mode","offset":16,"bytes":4,"value":2}],"params":[{"name":"tabA",)"
           R"("role":"table","bytes":40},{"name":"tabB","role":"table","bytes":28},{"name":"embed","role":"global",)"
           R"("bytes":64},{"name":"ids","role":"io","bind":"input:input_ids","dtype":"u32","bytes":64},{"name":"scr",)"
           R"("role":"scratch","bytes":128},{"name":"ones","role":"const","bytes":8,"fill_u16":15360},)"
           R"({"name":"logits","role":"io","bind":"logits","dtype":"f32","bytes":32}]}},)"
           R"("package":{"index":"index.txt","globals":"globals.bin","alignment":64,"layers":["layer_00.bin",)"
           R"("layer_01.bin","layer_02.bin"]}})";
}

inline std::string replaceAll(std::string text, const std::string& from, const std::string& to) {
    if (text.find(from) == std::string::npos) {
        throw std::logic_error("the fixture has no \"" + from + "\"");
    }
    for (auto at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) {
        text.replace(at, from.size(), to);
    }
    return text;
}

// What the input fixture below states: the model input per_layer_inputs, 3 f16 values per token. A launch's parameters
// are the config block, the table, embed, scr, then (decode) the input and logits, (prefill) ids, the input and logits.
constexpr std::uint32_t kInputWidth = 3;
constexpr const char* kInputPort = "per_layer_inputs";
constexpr std::size_t kDecodeInputParam = 4, kPrefillInputParam = 5;

// The one-table fixture whose kernels also take the model input per_layer_inputs (io bind "input:per_layer_inputs"):
// the decode kernel's buffer is one row, the prefill kernel's kMaxSeq rows.
inline std::string inputFixtureJson(const std::string& decodeBytes = "6", const std::string& prefillBytes = "96") {
    const std::string logits = R"({"name":"logits","role":"io","bind":"logits","dtype":"f32","bytes":32}]})";
    auto json = fixtureJson();
    json = replaceFirst(json,
                        logits + R"(,"prefill")",
                        R"({"name":"pli","role":"io","bind":"input:per_layer_inputs","dtype":"f16","bytes":)" +
                            decodeBytes + "}," + logits + R"(,"prefill")");
    return replaceFirst(json,
                        logits + R"(},"package")",
                        R"({"name":"pli","role":"io","bind":"input:per_layer_inputs","dtype":"f16","bytes":)" +
                            prefillBytes + "}," + logits + R"(},"package")");
}

// The input fixture without ids: the prefill kernel has no input_ids buffer and the decode kernel no token config word,
// the tokens come as the model input per_layer_inputs only (as a package that takes the embeddings of the tokens). The
// parameters are then the config block, the table, embed, scr, the input and logits in both kernels.
inline std::string noIdsFixtureJson() {
    return replaceFirst(replaceFirst(inputFixtureJson(),
                                     R"({"name":"ids","role":"io","bind":"input:input_ids","dtype":"u32","bytes":64},)",
                                     ""),
                        R"({"name":"token","offset":8,"bytes":4,"bind":"token"},)",
                        "");
}

// The message of what `f` throws; "<no exception>" when it does not.
template <class F>
std::string refusal(F&& f) {
    try {
        f();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "<no exception>";
}

// The byte every byte of weight `name` of layer `layer` (layer < 0: a global) is written with.
inline std::uint8_t weightFill(int layer, const std::string& name) {
    return static_cast<std::uint8_t>((layer + 2) * 16 + (name == "embed" ? 1 : 2));
}

// A package directory: the model.json, a kernel file per kernel, the weight files and their index. Removed with the
// object.
class TempPackage {
public:
    explicit TempPackage(const std::string& modelJson = fixtureJson(), bool complete = true) {
        std::random_device random;
        m_dir = std::filesystem::temp_directory_path() /
                ("ov_npu_megakernel_test_" + std::to_string((std::uint64_t(random()) << 32) | random()));
        std::filesystem::create_directories(m_dir);
        write("model.json", modelJson);
        if (!complete) {
            return;
        }
        write("npu5010_decode.elf", "decode-elf");
        write("npu5010_prefill.elf", "prefill-elf");
        write("globals.bin", std::string(kWeightBytes, static_cast<char>(weightFill(-1, "embed"))));
        write("layer_00.bin", std::string(kWeightBytes, static_cast<char>(weightFill(0, "wq"))));
        write("layer_01.bin", std::string(kWeightBytes, static_cast<char>(weightFill(1, "wq"))));
        write("index.txt", "globals.bin embed 0 64\nlayer_00.bin wq 0 64\nlayer_01.bin wq 0 64\n");
    }
    ~TempPackage() {
        std::error_code ec;
        std::filesystem::remove_all(m_dir, ec);
    }
    TempPackage(const TempPackage&) = delete;
    TempPackage& operator=(const TempPackage&) = delete;

    const std::filesystem::path& path() const {
        return m_dir;
    }
    void write(const std::string& file, const std::string& bytes) const {
        std::ofstream out(m_dir / file, std::ios::binary);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }
    void remove(const std::string& file) const {
        std::filesystem::remove(m_dir / file);
    }
    // The files of the kinds fixture: its kernels, the weights of its three layers and their index.
    void writeKindsFiles() const {
        write("npu5010_decode.elf", "decode-elf");
        write("npu5010_prefill.elf", "prefill-elf");
        write("globals.bin", std::string(kWeightBytes, static_cast<char>(weightFill(-1, "embed"))));
        write("layer_00.bin", std::string(kWeightBytes, static_cast<char>(weightFill(0, "wq"))));
        write("layer_01.bin", std::string(kWeightBytes + 16, static_cast<char>(weightFill(1, "wq"))));
        write("layer_02.bin", std::string(kWeightBytes, static_cast<char>(weightFill(2, "wq"))));
        write("index.txt",
              "globals.bin embed 0 64\nlayer_00.bin wq 0 64\nlayer_01.bin wq 0 64\nlayer_01.bin nb 64 16\n"
              "layer_02.bin wq 0 64\n");
    }

private:
    std::filesystem::path m_dir;
};

// What a launch of the mock device saw, copied before it ran.
struct LaunchRecord {
    std::string kernel;
    std::vector<std::uint32_t> config;  // the config block
    std::vector<std::uint32_t> table;   // the first layer table
    std::vector<std::uint32_t> tokens;  // the token buffer (the prefill kernel)
    std::vector<void*> params;          // the parameters, as the device got them (host memory of the mock)
    // the arena launch: the kernel's Args (word 0 the layout signature) and the step fields (position, n_tokens,
    // want_logits)
    std::vector<std::uint64_t> args;
    std::vector<std::uint32_t> step;
};

// What the version-3 fixture states (arenaFixtureJson): the Io regions, the Args of each kernel (word i + 1 is
// args[i]).
constexpr std::uint64_t kArenaLogitsOffset = 64, kArenaStatusOffset = 128, kArenaInputsOffset = 0,
                        kArenaStepOffset = 16;
constexpr std::size_t kArenaDecodeArgsWords = 11, kArenaPrefillArgsWords = 10;
constexpr std::uint64_t kArenaDecodeLayout = 0xa1, kArenaPrefillLayout = 0xb2;

// A device whose memory is host memory at fake device addresses above 4 GiB, and whose kernels are not run: a launch
// is recorded and answers as the test says (status, logits, a failure).
class MockDevice final : public GraphDevice {
public:
    explicit MockDevice(GraphSpec spec) : m_spec(std::move(spec)) {}

    // ---- what a launch does
    bool launchThrows = false;  // the launch fails with an exception
    bool statusOk = true;       // every SHAVE reports success...
    int failingShave = -1;      // ...except this one, when it is >= 0
    std::vector<float> logits = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f};
    std::vector<float> prefillLogits;  // when set, the prefill kernel writes these instead
    std::vector<LaunchRecord> launches;
    std::vector<std::string> kernels;  // the kernels created, in order
    std::vector<std::size_t> kernelSizes;

    // ---- memory
    // The allocations that were not released.
    std::size_t liveAllocations() const {
        return m_live.size();
    }
    // The next `n` allocations succeed, the one after throws; -1: never.
    void failAllocationAfter(long n) {
        m_failAfter = n;
    }
    // The host memory behind a device address of an allocation.
    std::uint8_t* hostPointer(std::uint64_t address) const {
        for (const auto& a : m_live) {
            if (address >= a.second.device && address < a.second.device + a.second.storage.size()) {
                return const_cast<std::uint8_t*>(a.second.storage.data()) + (address - a.second.device);
            }
        }
        OPENVINO_THROW("mock device: no allocation at ", address);
    }

    void* allocate(std::size_t bytes) override {
        if (m_failAfter == 0) {
            OPENVINO_THROW("mock device: out of memory");
        }
        if (m_failAfter > 0) {
            --m_failAfter;
        }
        Allocation a;
        a.storage.assign(bytes, 0xCD);  // not zero: the code under test must clear what it needs cleared
        a.device = (std::uint64_t(2) << 32) + m_next++ * 0x100000ull;
        void* ptr = a.storage.data();
        m_live[ptr] = std::move(a);
        return ptr;
    }
    void release(void* ptr) override {
        m_live.erase(ptr);
    }
    std::uint64_t deviceAddress(const void* ptr) const override {
        const auto* p = static_cast<const std::uint8_t*>(ptr);
        for (const auto& a : m_live) {
            const auto* base = a.second.storage.data();
            if (p >= base && p < base + a.second.storage.size()) {
                return a.second.device + static_cast<std::uint64_t>(p - base);
            }
        }
        OPENVINO_THROW("Megakernel: a pointer that is not in a device allocation");
    }

    std::shared_ptr<GraphKernel> createKernel(const std::string& name, const std::uint8_t*, std::size_t size) override {
        kernels.push_back(name);
        kernelSizes.push_back(size);
        return std::make_shared<Kernel>(*this, name);
    }
    const GraphSpec& spec() const override {
        return m_spec;
    }
    std::size_t maxParameters() const override {
        return maxParams;
    }

    std::size_t maxParams = 128;  // what the device takes in one launch
private:
    struct Allocation {
        std::vector<std::uint8_t> storage;
        std::uint64_t device = 0;
    };

    class Launch final : public GraphLaunch {
    public:
        Launch(MockDevice& device, std::string kernel) : m_device(device), m_kernel(std::move(kernel)) {}
        void run(const std::vector<void*>& params) override {
            if (params.size() == 4) {
                runLayout3(params);
                return;
            }
            const bool prefill = m_kernel == "prefill";
            LaunchRecord record;
            record.kernel = m_kernel;
            record.params = params;
            const auto* config = static_cast<const std::uint32_t*>(params.at(0));
            record.config.assign(config, config + kConfigWords);
            const auto* table = static_cast<const std::uint32_t*>(params.at(1));
            record.table.assign(table, table + kTableWords);
            if (prefill) {
                const auto* tokens = static_cast<const std::uint32_t*>(params.at(4));
                record.tokens.assign(tokens, tokens + kPrefillTokens);
            }
            m_device.launches.push_back(std::move(record));
            if (m_device.launchThrows) {
                throw std::runtime_error("mock device: the launch failed");
            }
            auto* status = static_cast<std::uint32_t*>(params.back());
            for (std::uint32_t w = 0; w < kWorkers; ++w) {
                status[w * kSlotWords] =
                    m_device.statusOk && static_cast<int>(w) != m_device.failingShave ? kStatusOk : 3;
            }
            void* logits = params.at(params.size() - 2);
            const auto& written = prefill && !m_device.prefillLogits.empty() ? m_device.prefillLogits : m_device.logits;
            std::memcpy(logits, written.data(), written.size() * sizeof(float));
        }

        // The version-3 fixture's kernels ({&Args, &Scratch, &State, &Io}): the table is Args word 1, the step, the
        // status and the logits are at their Io offsets, the ids are read through the slot of the region inputs.
        void runLayout3(const std::vector<void*>& params) {
            const bool prefill = m_kernel == "prefill";
            LaunchRecord record;
            record.kernel = m_kernel;
            record.params = params;
            const auto* args = static_cast<const std::uint64_t*>(params.at(0));
            record.args.assign(args, args + (prefill ? kArenaPrefillArgsWords : kArenaDecodeArgsWords));
            const auto* table = reinterpret_cast<const std::uint32_t*>(m_device.hostPointer(record.args.at(1)));
            record.table.assign(table, table + kTableWords);
            auto* io = static_cast<std::uint8_t*>(params.at(3));
            const auto* step = reinterpret_cast<const std::uint32_t*>(io + kArenaStepOffset);
            record.step.assign(step, step + 3);
            std::uint64_t ids = 0;
            std::memcpy(&ids, io + kArenaInputsOffset, sizeof(ids));
            const auto* tokens = reinterpret_cast<const std::uint32_t*>(m_device.hostPointer(ids));
            record.tokens.assign(tokens, tokens + (prefill ? step[1] : 1));
            m_device.launches.push_back(std::move(record));
            if (m_device.launchThrows) {
                throw std::runtime_error("mock device: the launch failed");
            }
            auto* status = reinterpret_cast<std::uint32_t*>(io + kArenaStatusOffset);
            for (std::uint32_t w = 0; w < kWorkers; ++w) {
                status[w * kSlotWords] =
                    m_device.statusOk && static_cast<int>(w) != m_device.failingShave ? kStatusOk : 3;
            }
            const auto& written = prefill && !m_device.prefillLogits.empty() ? m_device.prefillLogits : m_device.logits;
            std::memcpy(io + kArenaLogitsOffset, written.data(), written.size() * sizeof(float));
        }

    private:
        MockDevice& m_device;
        std::string m_kernel;
    };

    class Kernel final : public GraphKernel {
    public:
        Kernel(MockDevice& device, std::string name) : m_device(device), m_name(std::move(name)) {}
        const std::string& name() const override {
            return m_name;
        }
        std::unique_ptr<GraphLaunch> createLaunch() override {
            return std::make_unique<Launch>(m_device, m_name);
        }

    private:
        MockDevice& m_device;
        std::string m_name;
    };

    GraphSpec m_spec;
    std::map<void*, Allocation> m_live;
    std::uint64_t m_next = 1;
    long m_failAfter = -1;
};

// A package loaded on a MockDevice; `device` is owned by `package`.
struct Loaded {
    std::shared_ptr<Package> package;
    MockDevice* device = nullptr;
    GraphSpec spec;  // what the package asked the device for
};

inline Loaded load(const TempPackage& dir) {
    Loaded loaded;
    loaded.package = std::make_shared<Package>(dir.path(), DeviceFactory([&loaded](const GraphSpec& spec) {
                                                   loaded.spec = spec;
                                                   auto device = std::make_unique<MockDevice>(spec);
                                                   loaded.device = device.get();
                                                   return device;
                                               }));
    return loaded;
}

// The memory of the weight `name` of file `layer` (-1: a global).
inline std::uint8_t* weightOf(const Package& package, int layer, const std::string& name) {
    const auto& weights = package.manifest().weights;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        if (weights[i].layer == layer && weights[i].name == name) {
            return package.weight(i);
        }
    }
    throw std::runtime_error("no weight " + name + " in file " + std::to_string(layer));
}

inline std::vector<std::uint32_t> ids(std::uint32_t first, std::size_t n) {
    std::vector<std::uint32_t> ids(n);
    for (std::size_t i = 0; i < n; ++i) {
        ids[i] = static_cast<std::uint32_t>((first + i) % kVocab);
    }
    return ids;
}

}  // namespace intel_npu::megakernel::test
