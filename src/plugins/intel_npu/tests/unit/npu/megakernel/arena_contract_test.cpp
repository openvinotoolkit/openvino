// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// model.json version 3 (the arena launch): the manifest, the package's Args and tables, and a session's arenas, on the
// mock device.

#include "megakernel/contracts/arena/arena_contract.hpp"

#include <gtest/gtest.h>

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "megakernel/contracts/arena/launch_words.hpp"
#include "megakernel_test_utils.hpp"

namespace intel_npu::megakernel::test {
namespace {

// The one-table fixture as version 3: the same layers, weights and KV pages; the table's KV words are State offsets; a
// const resource (4); State holds the two page directories; Io holds the ids slot, the step, the logits and the status;
// the decode kernel takes its token as the first u32 of the ids, the prefill kernel the ids buffer.
std::string arenaFixtureJson() {
    return R"({"format":"npudsl-model","version":3,"abi":"compiler_list_v1","name":"tiny","arch":"tiny",)"
           R"("target":{"device_key":"5010","tiles":1,"shaves_per_tile":2,"workers":2,"cmx_budget_bytes":65536,)"
           R"("first_kernel_barrier":12},"status":{"slot_bytes":16,"ok":1,"profile_bytes":0,"trace_bytes":0},)"
           R"("limits":{"vocab":8,"max_seq":16},"resources":[{"type":"weight","file":"layer_00.bin","tensor":"wq",)"
           R"("bytes":64},{"type":"page_directory","name":"kv@0","pool":"kv","bytes":32},{"type":"weight",)"
           R"("file":"layer_01.bin","tensor":"wq","bytes":64},{"type":"page_directory","name":"kv@1","pool":"kv",)"
           R"("bytes":32},{"type":"const","fill_u16":15360,"bytes":8}],)"
           R"("pools":{"kv":{"page":4,"max_pages":4,"k_bytes":16,"v_bytes":16}},)"
           R"("tables":{"table":{"words":10,"init":[[0,7],[5,7]],"relocs":[[1,"abs",0],[3,"state",1],[6,"abs",2],)"
           R"([8,"state",3]]}},"arenas":{"state":{"bytes":8192,"place":[[1,0],[3,4096]]},"io":{"bytes":192,)"
           R"("regions":{"inputs":{"offset":0,"bytes":8},)"
           R"("step":{"offset":16,"bytes":16,"fields":{"position":0,"n_tokens":4,"want_logits":8}},)"
           R"("logits":{"offset":64,"bytes":32,"dtype":"f32"},)"
           R"("status":{"offset":128,"bytes":32}}},"scratch":{"bytes":256}},)"
           R"("inputs":[{"port":"input_ids","dtype":"u32","row_bytes":4}],)"
           R"("kernels":{"decode":{"name":"decode","layout":"00000000000000a1","scratch_bytes":128,)"
           R"("args":[{"tag":"abs","table":"table"},{"tag":"abs","global":"embed","bytes":64},)"
           R"({"tag":"scratch","offset":0},{"tag":"io","offset":64},{"tag":"abs","resource":4},)"
           R"({"tag":"io","offset":128},{"tag":"const","value":2},{"tag":"io_u32","offset":16},{"tag":"input_u32","offset":0},)"
           R"({"tag":"io_u32","offset":24}]},"prefill":{"name":"prefill","layout":"00000000000000b2","scratch_bytes":256,)"
           R"("args":[{"tag":"abs","table":"table"},{"tag":"abs","global":"embed","bytes":64},)"
           R"({"tag":"scratch","offset":128},{"tag":"io_ptr","offset":0},{"tag":"io","offset":64},)"
           R"({"tag":"io","offset":128},{"tag":"const","value":2},{"tag":"io_u32","offset":20},{"tag":"io_u32","offset":16}]}},)"
           R"("package":{"index":"index.txt","globals":"globals.bin","alignment":64,)"
           R"("layers":["layer_00.bin","layer_01.bin"]}})";
}

std::string elf(const std::string& kernel, std::uint64_t layout) {
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(layout));
    return std::string("\x7f") + "ELF npudsl-launch-abi:compiler_list_v1 npudsl-layout:" + kernel + ":" + hex;
}

// A version-3 package directory: the fixture's model.json and files, the kernels tagged for their layout.
std::unique_ptr<TempPackage> arenaPackage(const std::string& json = arenaFixtureJson()) {
    auto dir = std::make_unique<TempPackage>(json);
    dir->write("npu5010_decode.elf", elf("decode", kArenaDecodeLayout));
    dir->write("npu5010_prefill.elf", elf("prefill", kArenaPrefillLayout));
    return dir;
}

std::uint64_t u64At(const std::uint8_t* p) {
    std::uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

TEST(MegakernelArenaManifest, ReadsTheArenasAndTheArgs) {
    const auto m = parseManifest(arenaFixtureJson());
    EXPECT_EQ(m.version, 3u);
    ASSERT_TRUE(m.arenas.has_value());
    EXPECT_EQ(m.arenas->stateBytes, 8192u);
    EXPECT_EQ(m.arenas->statePlace[1], 0u);
    EXPECT_EQ(m.arenas->statePlace[3], 4096u);
    EXPECT_EQ(m.arenas->statePlace[0], Arenas::kNoPlace);
    EXPECT_EQ(m.arenas->io.at("status").offset, kArenaStatusOffset);
    EXPECT_TRUE(m.hasIds);
    EXPECT_TRUE(m.inputs.empty());  // input_ids is not a row input
    EXPECT_EQ(m.maxTokens, m.maxSeq);
    EXPECT_EQ(m.decode.layout, kArenaDecodeLayout);
    EXPECT_EQ(m.decode.args.size() + 1, kArenaDecodeArgsWords);
    EXPECT_EQ(m.prefill.args.size() + 1, kArenaPrefillArgsWords);
    EXPECT_EQ(m.decode.launchParameters(), 4u);
    EXPECT_EQ(m.arenas->step.at("n_tokens"), kArenaStepOffset + 4);
    EXPECT_EQ(m.tables.at("table").addresses.size(), 2u);
    EXPECT_EQ(m.tables.at("table").stateRelocs.size(), 2u);
    EXPECT_EQ(m.globals.at("embed"), 64u);
}

struct Refusal {
    const char* name;
    const char* from;
    const char* to;
    const char* says;
};

class MegakernelArenaRefusal : public ::testing::TestWithParam<Refusal> {};

TEST_P(MegakernelArenaRefusal, IsRefusedByName) {
    const auto& r = GetParam();
    const auto json = replaceFirst(arenaFixtureJson(), r.from, r.to);
    EXPECT_THAT(refusal([&] {
                    parseManifest(json);
                }),
                ::testing::HasSubstr(r.says));
}

INSTANTIATE_TEST_SUITE_P(
    Rows,
    MegakernelArenaRefusal,
    ::testing::Values(
        Refusal{"abi", R"("abi":"compiler_list_v1")", R"("abi":"gc_wrapper_v1")", "compiler_list_v1"},
        Refusal{"max_tokens", R"("max_seq":16})", R"("max_seq":16,"max_tokens":16})", "limits.max_tokens"},
        Refusal{"state_reloc_on_weight", R"([1,"abs",0])", R"([1,"state",0])", "tables.table.relocs"},
        Refusal{"abs_reloc_on_state", R"([3,"state",1])", R"([3,"abs",1])", "tables.table.relocs"},
        Refusal{"unplaced_state", R"("place":[[1,0],[3,4096]])", R"("place":[[1,0]])", "places no offset"},
        Refusal{"overlapping_state", R"([3,4096])", R"([3,16])", "overlap"},
        Refusal{"status_not_last",
                R"("status":{"offset":128,"bytes":32})",
                R"("status":{"offset":8,"bytes":32})",
                "arenas.io.regions"},
        Refusal{"status_size",
                R"("status":{"offset":128,"bytes":32})",
                R"("status":{"offset":128,"bytes":16})",
                "workers x"},
        Refusal{"io_not_a_region",
                R"({"tag":"io","offset":64},{"tag":"abs","resource":4})",
                R"({"tag":"io","offset":72},{"tag":"abs","resource":4})",
                "is the start of no"},
        Refusal{"input_u32_not_ids",
                R"({"tag":"input_u32","offset":0})",
                R"({"tag":"input_u32","offset":8})",
                "input_ids"},
        Refusal{"unknown_tag",
                R"({"tag":"io_u32","offset":16},{"tag":"input_u32")",
                R"({"tag":"position"},{"tag":"input_u32")",
                "unknown tag"},
        Refusal{"io_u32_not_a_step_field",
                R"({"tag":"io_u32","offset":24}])",
                R"({"tag":"io_u32","offset":28}])",
                "is no field of the region step"},
        Refusal{"step_field_outside", R"("want_logits":8)", R"("want_logits":16)", "inside the region"},
        Refusal{"no_step",
                R"("step":{"offset":16,"bytes":16,"fields":{"position":0,"n_tokens":4,"want_logits":8}},)",
                "",
                "needs the region step"},
        Refusal{"bad_layout", R"("layout":"00000000000000a1")", R"("layout":"a1")", "16 lowercase hex"},
        Refusal{"resource_not_const",
                R"({"tag":"abs","resource":4})",
                R"({"tag":"abs","resource":0})",
                "no const resource"},
        Refusal{"global_without_bytes",
                R"({"tag":"abs","global":"embed","bytes":64},{"tag":"scratch","offset":0})",
                R"({"tag":"abs","global":"embed"},{"tag":"scratch","offset":0})",
                "missing \"bytes\""},
        Refusal{"scratch_past_kernel",
                R"({"tag":"scratch","offset":0})",
                R"({"tag":"scratch","offset":128})",
                "scratch_bytes"},
        Refusal{"prefill_without_ids", R"({"tag":"io_ptr","offset":0},)", "", "does not take the model input"},
        Refusal{"version2_keys",
                R"("scratch_bytes":256,)",
                R"("scratch_bytes":256,"params":[],)",
                "belongs to version 2"}),
    [](const ::testing::TestParamInfo<Refusal>& info) {
        return std::string(info.param.name);
    });

TEST(MegakernelArenaPackage, WritesTheArgsAndTheTablesOnce) {
    const auto dir = arenaPackage();
    const auto loaded = load(*dir);
    const auto& package = *loaded.package;
    auto& device = *loaded.device;
    const auto* table = static_cast<const std::uint32_t*>(
        static_cast<void*>(device.hostPointer(static_cast<const std::uint64_t*>(package.args(0))[1])));
    // weight words: device addresses; state words: offsets in State
    EXPECT_EQ(table[0], kKindId);
    EXPECT_EQ(table[1] | (std::uint64_t(table[2]) << 32), device.deviceAddress(weightOf(package, 0, "wq")));
    EXPECT_EQ(table[3] | (std::uint64_t(table[4]) << 32), 0u);
    EXPECT_EQ(table[8] | (std::uint64_t(table[9]) << 32), 4096u);
    const auto* bind = static_cast<const std::uint64_t*>(package.args(0));
    EXPECT_EQ(bind[0], kArenaDecodeLayout);
    EXPECT_EQ(bind[2], device.deviceAddress(package.global("embed")));
    EXPECT_EQ(bind[3], 0u | 1u);  // scratch 0
    EXPECT_EQ(bind[4], kArenaLogitsOffset | 3u);
    const auto* ones = reinterpret_cast<const std::uint16_t*>(device.hostPointer(bind[5]));
    EXPECT_EQ(ones[0], 15360u);
    EXPECT_EQ(ones[3], 15360u);
    EXPECT_EQ(bind[6], kArenaStatusOffset | 3u);
    EXPECT_EQ(bind[7], 2u << 3);                              // const 2
    EXPECT_EQ(bind[8], (kArenaStepOffset << 3) | 1u);         // io_u32: the step's position
    EXPECT_EQ(bind[9], (kArenaInputsOffset << 3) | 2u);       // input_u32: the first id
    EXPECT_EQ(bind[10], ((kArenaStepOffset + 8) << 3) | 1u);  // io_u32: want_logits
    const auto* prefill = static_cast<const std::uint64_t*>(package.args(1));
    EXPECT_EQ(prefill[0], kArenaPrefillLayout);
    EXPECT_EQ(prefill[4], kArenaInputsOffset | 4u);             // io_ptr
    EXPECT_EQ(prefill[8], ((kArenaStepOffset + 4) << 3) | 1u);  // io_u32: n_tokens
}

TEST(MegakernelArenaPackage, RefusesAKernelOfAnotherLayout) {
    {
        const auto dir = arenaPackage();
        dir->write("npu5010_decode.elf", elf("decode", 0xa2));  // the Args of another build
        EXPECT_THAT(refusal([&] {
                        load(*dir);
                    }),
                    ::testing::HasSubstr("npudsl-layout:decode:00000000000000a1"));
    }
    {
        const TempPackage dir;  // version 2 with an arena-launch kernel
        dir.write("npu5010_decode.elf", elf("decode", kArenaDecodeLayout));
        EXPECT_THAT(refusal([&] {
                        load(dir);
                    }),
                    ::testing::HasSubstr("built for the arena launch"));
    }
}

TEST(MegakernelArenaSession, LaunchesWithFourAddressesAndTheStepInIo) {
    const auto dir = arenaPackage();
    const auto loaded = load(*dir);
    auto& device = *loaded.device;
    Session session(loaded.package);
    const auto prompt = ids(3, 5);
    std::vector<float> logits(kVocab);
    session.eval(StepInput(prompt.data()), 5, 0, logits.data());
    const std::uint32_t next = 1;
    session.eval(StepInput(&next), 1, 5, logits.data());

    ASSERT_EQ(device.launches.size(), 2u);
    const auto& p = device.launches[0];
    EXPECT_EQ(p.kernel, "prefill");
    ASSERT_EQ(p.params.size(), 4u);
    EXPECT_EQ(p.params[0], loaded.package->args(1));
    EXPECT_EQ(p.params[1], loaded.package->scratchArena());
    EXPECT_EQ(p.step, (std::vector<std::uint32_t>{0, 5, 1}));  // position, n_tokens, want_logits
    EXPECT_EQ(p.tokens, prompt);
    EXPECT_EQ(p.args[0], kArenaPrefillLayout);
    const auto& d = device.launches[1];
    EXPECT_EQ(d.kernel, "decode");
    EXPECT_EQ(d.step, (std::vector<std::uint32_t>{5, 1, 1}));
    EXPECT_EQ(d.params[2], p.params[2]);  // the same State and Io
    EXPECT_EQ(d.params[3], p.params[3]);
    EXPECT_EQ(d.tokens, std::vector<std::uint32_t>{next});
    EXPECT_EQ(logits, device.logits);

    // The page directories in State point at the pages of positions 0..5: two pages of each layer.
    const auto* state = static_cast<const std::uint8_t*>(d.params[2]);
    for (const std::uint64_t place : {0u, 4096u}) {
        const auto* dir0 = reinterpret_cast<const std::uint32_t*>(state + place);
        EXPECT_NE(dir0[0] | (std::uint64_t(dir0[1]) << 32), 0u);
        EXPECT_NE(dir0[2] | (std::uint64_t(dir0[3]) << 32), 0u);
        EXPECT_EQ(dir0[4] | (std::uint64_t(dir0[5]) << 32), 0u);
    }
}

TEST(MegakernelArenaSession, AFailedShaveIsReported) {
    const auto dir = arenaPackage();
    const auto loaded = load(*dir);
    loaded.device->failingShave = 1;
    Session session(loaded.package);
    const auto prompt = ids(0, 3);
    std::vector<float> logits(kVocab);
    EXPECT_THAT(refusal([&] {
                    session.eval(StepInput(prompt.data()), 3, 0, logits.data());
                }),
                ::testing::HasSubstr("prefill: SHAVE 1 status 3"));
}

// The fixture with the model input per_layer_inputs (3 f16 per token) beside the ids, and a state h (16 bytes, not
// paged).
std::string arenaInputFixtureJson() {
    auto json = replaceFirst(arenaFixtureJson(),
                             R"({"type":"const","fill_u16":15360,"bytes":8}])",
                             R"({"type":"const","fill_u16":15360,"bytes":8},{"type":"state","name":"h@0","bytes":16,)"
                             R"("rewind":"none"}])");
    json = replaceFirst(json,
                        R"([8,"state",3]]}})",
                        R"([8,"state",3]]},"tab2":{"words":2,"init":[],"relocs":[[0,"state",5]]}})");
    json = replaceFirst(json, R"([3,4096]])", R"([3,4096],[5,6144]])");
    json = replaceFirst(json, R"("inputs":{"offset":0,"bytes":8})", R"("inputs":{"offset":0,"bytes":16})");
    json = replaceFirst(json,
                        R"("inputs":[{"port":"input_ids","dtype":"u32","row_bytes":4}])",
                        R"("inputs":[{"port":"input_ids","dtype":"u32","row_bytes":4},)"
                        R"({"port":"per_layer_inputs","dtype":"f16","row_bytes":6}])");
    json = replaceFirst(json,
                        R"({"tag":"io_u32","offset":24}])",
                        R"({"tag":"io_u32","offset":24},{"tag":"io_ptr","offset":8}])");
    json = replaceFirst(json,
                        R"({"tag":"io_u32","offset":16}]})",
                        R"({"tag":"io_u32","offset":16},{"tag":"io_ptr","offset":8},)"
                        R"({"tag":"abs","table":"tab2"}]})");
    return json;
}

TEST(MegakernelArenaSession, GrowsAnInputBufferToTheRequest) {
    const auto dir = arenaPackage(arenaInputFixtureJson());
    const auto loaded = load(*dir);
    auto& device = *loaded.device;
    ASSERT_EQ(loaded.package->manifest().inputs.size(), 1u);
    Session session(loaded.package);
    const auto prompt = ids(0, 12);
    std::vector<std::uint8_t> rows(12 * 6);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        rows[i] = static_cast<std::uint8_t>(i);
    }
    StepInput input(prompt.data());
    input.rows.push_back(rows.data());
    std::vector<float> logits(kVocab);
    const auto before = device.liveAllocations();
    session.eval(input, 12, 0, logits.data());  // 72 bytes of rows: more than the first buffer (64)
    EXPECT_EQ(device.liveAllocations(),
              before + 2);  // a run of 3 pages per layer; the input buffer replaced, not added

    const auto* io = static_cast<const std::uint8_t*>(device.launches.back().params[3]);
    const std::uint8_t* buffer = device.hostPointer(u64At(io + 8));
    EXPECT_EQ(std::vector<std::uint8_t>(buffer, buffer + rows.size()), rows);
}

TEST(MegakernelArenaSession, ResetZeroesTheStateButKeepsThePages) {
    const auto dir = arenaPackage(arenaInputFixtureJson());
    const auto loaded = load(*dir);
    auto& device = *loaded.device;
    Session session(loaded.package);
    const auto prompt = ids(0, 2);
    std::vector<std::uint8_t> rows(2 * 6, 1);
    StepInput input(prompt.data());
    input.rows.push_back(rows.data());
    std::vector<float> logits(kVocab);
    session.eval(input, 2, 0, logits.data());
    auto* state = static_cast<std::uint8_t*>(device.launches.back().params[2]);
    std::memset(state + 6144, 0x5A, 16);  // what a kernel left in h
    const auto page = u64At(state);
    EXPECT_FALSE(session.canRewindTo(1));  // h is not paged and no ring
    session.reset();
    EXPECT_EQ(std::vector<std::uint8_t>(state + 6144, state + 6160), std::vector<std::uint8_t>(16, 0));
    EXPECT_EQ(u64At(state), page);
    // tab2 holds the State offset of h
    const auto* bind = static_cast<const std::uint64_t*>(loaded.package->args(1));
    const auto* tab2 = reinterpret_cast<const std::uint32_t*>(device.hostPointer(bind[11]));
    EXPECT_EQ(tab2[0], 6144u);
}

}  // namespace
}  // namespace intel_npu::megakernel::test
