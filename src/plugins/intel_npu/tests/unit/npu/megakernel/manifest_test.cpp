// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// parseManifest() on the model.json of a package: what it reads, and that each thing the plugin cannot run is refused
// by the field's name. These tests run on the host with no NPU.

#include "megakernel/manifest/manifest.hpp"

#include <gtest/gtest.h>

#include "megakernel_test_utils.hpp"

namespace intel_npu::megakernel::test {
namespace {

using ::testing::HasSubstr;

TEST(MegakernelManifest, ReadsTheFixture) {
    const Manifest m = parseManifest(fixtureJson());
    EXPECT_EQ(m.name, "tiny");
    EXPECT_EQ(m.deviceKey, "5010");
    EXPECT_EQ(m.tiles, 1u);
    EXPECT_EQ(m.shavesPerTile, 2u);
    EXPECT_EQ(m.workers, 2u);
    EXPECT_EQ(m.cmxBudgetBytes, 65536u);
    EXPECT_EQ(m.firstKernelBarrier, kFirstKernelBarrier);
    EXPECT_EQ(m.statusSlotBytes, 16u);
    EXPECT_EQ(m.statusOk, kStatusOk);
    EXPECT_EQ(m.vocab, kVocab);
    EXPECT_EQ(m.maxSeq, kMaxSeq);
    EXPECT_EQ(m.maxTokens, 16u);
    EXPECT_EQ(m.logitsRows, kVocab);

    // per layer a weight and a page directory, the directories in the pool kv
    ASSERT_EQ(m.resources.size(), 4u);
    EXPECT_EQ(m.resources[0].type, ResourceType::Weight);
    EXPECT_EQ(m.resources[0].file, "layer_00.bin");
    EXPECT_EQ(m.resources[0].tensor, "wq");
    EXPECT_EQ(m.weights[m.resources[0].weight].layer, 0);
    EXPECT_EQ(m.weights[m.resources[2].weight].layer, 1);
    EXPECT_EQ(m.resources[1].type, ResourceType::PageDirectory);
    EXPECT_EQ(m.resources[1].name, "kv@0");
    EXPECT_EQ(m.resources[1].bytes, kMaxPages * 8u);
    ASSERT_TRUE(m.pages.has_value());
    EXPECT_EQ(m.pages->page, kPage);
    EXPECT_EQ(m.pages->maxPages, kMaxPages);
    EXPECT_EQ(m.pages->kBytes + m.pages->vBytes, std::uint64_t(kPageBytes));

    ASSERT_EQ(m.tables.size(), 1u);
    const auto& table = m.tables.at("table");
    EXPECT_EQ(table.words, kTableWords);
    EXPECT_EQ(table.init, (std::vector<std::pair<std::uint32_t, std::uint32_t>>{{0, kKindId}, {5, kKindId}}));
    EXPECT_EQ(table.addresses, (std::vector<std::pair<std::uint32_t, std::size_t>>{{1, 0}, {3, 1}, {6, 2}, {8, 3}}));

    // the globals come first, then the weight resources in their order
    ASSERT_EQ(m.weights.size(), 3u);
    EXPECT_EQ(m.weights[0].name, "embed");
    EXPECT_EQ(m.weights[0].layer, -1);
    EXPECT_EQ(m.weights[0].bytes, 64u);
    EXPECT_EQ(m.weights[1].name, "wq");
    EXPECT_EQ(m.weights[1].layer, 0);
    EXPECT_EQ(m.weights[2].layer, 1);

    EXPECT_EQ(m.decode.name, "decode");
    ASSERT_NE(m.decode.configBind("position"), nullptr);
    EXPECT_EQ(m.decode.configBind("position")->offset, 4u);
    EXPECT_EQ(m.decode.configBind("n_tokens"), nullptr);
    ASSERT_NE(m.prefill.ioBind(kIdsBind), nullptr);
    EXPECT_EQ(m.prefill.ioBind(kIdsBind)->bytes, kPrefillTokens * 4u);
    EXPECT_TRUE(m.hasIds);
    EXPECT_TRUE(m.inputs.empty());
    EXPECT_EQ(m.package.alignment, 64u);
    EXPECT_EQ(m.package.layers.size(), 2u);
}

TEST(MegakernelManifest, ConstantConfigFieldsAreKept) {
    const Manifest m = parseManifest(fixtureJson());
    ASSERT_EQ(m.decode.config.size(), 5u);
    EXPECT_TRUE(m.decode.config[0].hasValue) << "the layer count is a constant of the build";
    EXPECT_EQ(m.decode.config[0].value, kLayers);
    EXPECT_TRUE(m.decode.config[4].hasValue);
    EXPECT_EQ(m.decode.config[4].value, 1u);
    EXPECT_TRUE(m.prefill.config[3].hasValue);
    EXPECT_EQ(m.prefill.config[3].value, 2u);
}

TEST(MegakernelManifest, ThePrefillBufferMustHoldTheWholeContext) {
    const auto small =
        replaceFirst(fixtureJson(), R"("bind":"input:input_ids","dtype":"u32","bytes":64)", R"("bind":"input:input_ids","dtype":"u32","bytes":60)");
    EXPECT_THAT(refusal([&] {
                    parseManifest(small);
                }),
                HasSubstr("fewer than limits.max_seq"));
}

TEST(MegakernelManifest, ThePaddedRowsOfAHeadAreNoTokens) {
    EXPECT_EQ(parseManifest(fixtureJson()).modelVocab, kVocab) << "no padding unless the package says so";
    const auto padded = replaceFirst(fixtureJson(), R"("limits":{"vocab":8,)", R"("limits":{"vocab":8,"model_vocab":6,)");
    EXPECT_EQ(parseManifest(padded).modelVocab, 6u);
    EXPECT_EQ(parseManifest(padded).vocab, kVocab);
    const auto beyond = replaceFirst(fixtureJson(), R"("limits":{"vocab":8,)", R"("limits":{"vocab":8,"model_vocab":9,)");
    EXPECT_THAT(refusal([&] {
                    parseManifest(beyond);
                }),
                HasSubstr("limits.model_vocab"));
}

TEST(MegakernelManifest, FirstKernelBarrierIsRequired) {
    // A package without it would give the NPU compiler every barrier and the kernels' own barrier writes would be
    // dropped.
    const auto without = replaceFirst(fixtureJson(), R"(,"first_kernel_barrier":12)", "");
    const auto message = refusal([&] {
        parseManifest(without);
    });
    EXPECT_THAT(message, HasSubstr("first_kernel_barrier"));
    EXPECT_THAT(message, HasSubstr("missing"));
}

TEST(MegakernelManifest, FirstKernelBarrierRange) {
    const auto with = [](const std::string& value) {
        return replaceFirst(fixtureJson(), R"("first_kernel_barrier":12)", R"("first_kernel_barrier":)" + value);
    };
    EXPECT_EQ(parseManifest(with("0")).firstKernelBarrier, 0u);  // the kernels program none: the compiler owns all
    EXPECT_EQ(parseManifest(with("64")).firstKernelBarrier, 64u);
    EXPECT_THAT(refusal([&] {
                    parseManifest(with("65"));
                }),
                HasSubstr("must be at most 64"));
    EXPECT_THAT(refusal([&] {
                    parseManifest(with("-1"));
                }),
                HasSubstr("first_kernel_barrier"));
    EXPECT_THAT(refusal([&] {
                    parseManifest(with("\"12\""));
                }),
                HasSubstr("first_kernel_barrier"));
}

TEST(MegakernelManifest, ANumberThatIsNotAnExactUnsignedIntegerIsRefused) {
    const auto with = [](const std::string& value) {
        return replaceFirst(fixtureJson(), R"("first_kernel_barrier":12)", R"("first_kernel_barrier":)" + value);
    };
    for (const char* number : {"12.0", "1.2e1", "1e1", "18446744073709551616", "4294967296"}) {
        EXPECT_THAT(refusal([&] {
                        parseManifest(with(number));
                    }),
                    HasSubstr("first_kernel_barrier"))
            << number;
    }
}

TEST(MegakernelManifest, ADuplicateKeyTakesTheLastValue) {
    // nlohmann/json keeps the last of two equal keys
    const auto twice = replaceFirst(fixtureJson(),
                                    R"("first_kernel_barrier":12)",
                                    R"("first_kernel_barrier":12,"first_kernel_barrier":0)");
    EXPECT_EQ(parseManifest(twice).firstKernelBarrier, 0u);
}

TEST(MegakernelManifest, ALogitsHeadSmallerThanTheVocabularyIsRead) {
    const auto partial = replaceFirst(fixtureJson(), R"("max_tokens":16})", R"("max_tokens":16,"logits_rows":4})");
    const auto narrow = replaceAll(partial, R"("dtype":"f32","bytes":32})", R"("dtype":"f32","bytes":16})");
    const Manifest m = parseManifest(narrow);
    EXPECT_EQ(m.logitsRows, 4u);
    EXPECT_EQ(m.vocab, kVocab);
}

struct Refused {
    const char* what;      // the case
    const char* from;      // the exact text of the fixture that is changed...
    const char* to;        // ...to this
    const char* mentions;  // the message names this
};

class MegakernelManifestRefused : public ::testing::TestWithParam<Refused> {};

TEST_P(MegakernelManifestRefused, ByTheNameOfTheField) {
    const auto& c = GetParam();
    const auto json = replaceFirst(fixtureJson(), c.from, c.to);
    EXPECT_THAT(refusal([&] {
                    parseManifest(json);
                }),
                HasSubstr(c.mentions))
        << c.what;
}

INSTANTIATE_TEST_SUITE_P(
    Fields,
    MegakernelManifestRefused,
    ::testing::Values(
        Refused{"another format", R"("npudsl-model")", R"("other")", "format"},
        Refused{"version 1", R"("version":2)", R"("version":1)", "bindings.py upgrade"},
        Refused{"a part of version 1", R"("name":"tiny",)", R"("name":"tiny","kv_source":[0,1],)", "kv_source"},
        Refused{"workers that are not tiles x shaves", R"("workers":2)", R"("workers":3)", "tiles/shaves_per_tile"},
        Refused{"no CMX budget", R"("cmx_budget_bytes":65536,)", "", "cmx_budget_bytes"},
        Refused{"a status slot too small", R"("slot_bytes":16)", R"("slot_bytes":8)", "slot_bytes"},
        Refused{"logits_rows above the vocabulary",
                R"("max_tokens":16})",
                R"("max_tokens":16,"logits_rows":9})",
                "logits_rows"},
        Refused{"a pipeline beyond a plain llm",
                R"("name":"tiny",)",
                R"("name":"tiny","pipeline":{"draft":1},)",
                "pipeline.draft"},
        Refused{"a resource of an unknown type", R"("type":"page_directory")", R"("type":"kv")", "resources[1].type"},
        Refused{"a resource key the plugin does not know",
                R"("tensor":"wq","bytes":64})",
                R"("tensor":"wq","bytes":64,"offload":true})",
                "resources[0].offload: is not supported"},
        Refused{"a resource of no bytes", R"("tensor":"wq","bytes":64})", R"("tensor":"wq","bytes":0})", "nonzero"},
        Refused{"a directory of another size",
                R"("pool":"kv","bytes":32})",
                R"("pool":"kv","bytes":40})",
                "max_pages x 8"},
        Refused{"a directory of a pool that does not exist", R"("pool":"kv")", R"("pool":"kv2")", "resources[1].pool"},
        Refused{"a pool the plugin does not know", R"("pools":{"kv":)", R"("pools":{"kv2":)", "pools.kv2"},
        Refused{"a page with a zero field", R"("k_bytes":16)", R"("k_bytes":0)", "every field must be nonzero"},
        Refused{"one tensor twice",
                R"("file":"layer_01.bin","tensor":"wq")",
                R"("file":"layer_00.bin","tensor":"wq")",
                "twice"},
        Refused{"a weight in no file of the package",
                R"("file":"layer_01.bin","tensor":"wq")",
                R"("file":"layer_09.bin","tensor":"wq")",
                "is in no file of package.layers"},
        Refused{"an address of a resource that does not exist", "[8,3]", "[8,9]", "does not exist"},
        Refused{"an address past the end of the table", "[8,3]", "[9,3]", "outside the table or written twice"},
        Refused{"a word written twice", "[6,2]", "[5,2]", "outside the table or written twice"},
        Refused{"a resource no table points at", "[8,3]", "[8,1]", "resources[3]: no table word points at it"},
        Refused{"an init value above 32 bits", "[5,7]", "[5,4294967296]", "exceeds 32 bits"},
        Refused{"a table parameter smaller than its table",
                R"("role":"table","bytes":40)",
                R"("role":"table","bytes":36)",
                "smaller than the table's words"},
        Refused{"a table parameter that is no table",
                R"({"name":"table","role":"table")",
                R"({"name":"tab2","role":"table")",
                "is no table of the manifest"},
        Refused{"a table no kernel takes",
                R"("tables":{)",
                R"("tables":{"spare":{"words":1,"init":[],"addresses":[]},)",
                "tables.spare: no kernel takes it"},
        Refused{"a table with an unknown key",
                R"("words":10,)",
                R"("words":10,"rows":2,)",
                "tables.table.rows: is not supported"},
        Refused{"the layer count as a bind", R"("bind":"position")", R"("bind":"n_layers")", "unknown bind"},
        Refused{"an unknown config bind", R"("bind":"position")", R"("bind":"bogus")", "unknown bind"},
        Refused{"a kernel with no logits",
                R"(,{"name":"logits","role":"io","bind":"logits","dtype":"f32","bytes":32})",
                "",
                "needs a logits io"},
        Refused{"logits of another size",
                R"("dtype":"f32","bytes":32)",
                R"("dtype":"f32","bytes":16)",
                "logits must be"},
        Refused{"a role that does not exist",
                R"("role":"scratch")",
                R"("role":"remote")",
                "must be table, global, scratch, const or io"},
        Refused{"the ones role of version 1", R"("role":"scratch")", R"("role":"ones")", "role"},
        Refused{"two kernels of one name", R"("name":"decode")", R"("name":"prefill")", "distinct"},
        Refused{"a kinds file", R"("globals":"globals.bin",)", R"("globals":"globals.bin","kinds":"l.txt",)", "kinds"},
        Refused{"a package file outside the directory",
                R"("index":"index.txt")",
                R"("index":"../index.txt")",
                "unsafe or duplicate file name"},
        Refused{"an alignment that is not a power of two", R"("alignment":64)", R"("alignment":48)", "power of two"}));

TEST(MegakernelManifest, NotJsonAtAll) {
    EXPECT_THAT(refusal([] {
                    parseManifest("this is not json");
                }),
                HasSubstr("document"));
    EXPECT_THAT(refusal([] {
                    parseManifest("[]");
                }),
                HasSubstr("must be an object"));
}

// ---- tables of their own per kind, shared and ring state, a const parameter and the pipeline options

TEST(MegakernelManifestKinds, TheKindsFixtureIsRead) {
    const Manifest m = parseManifest(kindsFixtureJson());
    ASSERT_EQ(m.tables.size(), 2u);
    EXPECT_EQ(m.tables.at("tabA").words, 2 * kTableAWords);
    EXPECT_EQ(m.tables.at("tabB").words, kTableBWords);
    EXPECT_TRUE(m.tables.at("tabA").init.empty());
    // layer 2 (the second row of tabA) points at the state of layer 0
    const auto& a = m.tables.at("tabA").addresses;
    ASSERT_EQ(a.size(), 4u);
    EXPECT_EQ(a[1].second, a[3].second);
    std::vector<const ResourceDesc*> states;
    for (const auto& r : m.resources) {
        if (r.type == ResourceType::State) {
            states.push_back(&r);
        }
    }
    ASSERT_EQ(states.size(), 2u);
    EXPECT_EQ(states[0]->bytes, 16u);
    EXPECT_EQ(states[1]->bytes, 32u);
    ASSERT_TRUE(states[0]->ring.has_value());
    EXPECT_EQ(states[0]->ring->length, 8u);
    EXPECT_EQ(states[0]->ring->window, 4u);
    EXPECT_FALSE(m.pages.has_value());
    EXPECT_EQ(m.decode.params[4].role, ParamRole::Const);
    EXPECT_EQ(m.decode.params[4].fill, 0x3C00);
    EXPECT_EQ(m.statusCmx, 3u);
    EXPECT_TRUE(m.prefillKvOnly);
    // the weights are those the resources name: nb is only layer 1's
    std::size_t nb = 0;
    for (const auto& w : m.weights) {
        nb += w.name == "nb" ? 1 : 0;
    }
    EXPECT_EQ(nb, 1u);
}

TEST(MegakernelManifestKinds, TheOneTableFixtureHasNoOptions) {
    const Manifest m = parseManifest(fixtureJson());
    EXPECT_FALSE(m.prefillKvOnly);
}

TEST(MegakernelManifestKinds, PageDirectoriesOfSeveralTablesShareThePool) {
    const Manifest m = parseManifest(pagedKindsFixtureJson());
    std::size_t directories = 0;
    for (const auto& r : m.resources) {
        directories += r.type == ResourceType::PageDirectory ? 1 : 0;
    }
    EXPECT_EQ(directories, 2u);
    ASSERT_TRUE(m.pages.has_value());
}

TEST(MegakernelManifestKinds, HeaderWordsAreConstantWordsOfTheTable) {
    const Manifest m = parseManifest(headerKindFixtureJson());
    EXPECT_EQ(m.tables.at("table").init,
              (std::vector<std::pair<std::uint32_t, std::uint32_t>>{{0, kKindId}, {5, 9}}));
}

TEST(MegakernelManifestKinds, TheDecodeAltKernelIsReadAndSharesTheBuffersOfTheOthers) {
    const Manifest m = parseManifest(decodeAltFixtureJson());
    ASSERT_TRUE(m.decodeAlt.has_value());
    EXPECT_EQ(m.decodeAlt->from, 8u);
    EXPECT_EQ(m.decodeAlt->kernel.name, "decode_alt");
    EXPECT_EQ(m.kernels().size(), 3u);
    EXPECT_EQ(m.kernels()[kDecodeKernel], &m.decode);
    EXPECT_EQ(m.kernels()[kPrefillKernel], &m.prefill);
    EXPECT_EQ(m.kernels()[kDecodeAltKernel], &m.decodeAlt->kernel);
    EXPECT_FALSE(parseManifest(fixtureJson()).decodeAlt.has_value());
}

TEST(MegakernelManifestKinds, ADecodeAltIsRefusedByTheNameOfTheField) {
    const auto parse = [](const std::string& from, const std::string& to) {
        return refusal([&] {
            parseManifest(replaceFirst(decodeAltFixtureJson(), from, to));
        });
    };
    EXPECT_THAT(parse(R"("from":8)", R"("from":0)"), HasSubstr("pipeline.decode_alt.from: must be 1..max_seq - 1"));
    EXPECT_THAT(parse(R"("from":8)", R"("from":16)"), HasSubstr("pipeline.decode_alt.from"));
    EXPECT_THAT(parse(R"("stage":"alt")", R"("stage":"decode")"), HasSubstr("must be a kernel of its own"));
    EXPECT_THAT(parse(R"("stage":"alt")", R"("stage":"missing")"), HasSubstr("only decode, prefill"))
        << "the stage is not a kernel the pipeline names, so the kernel that is there is unexpected";
    EXPECT_THAT(parse(R"("name":"decode_alt")", R"("name":"decode")"), HasSubstr("decode_alt must be a kernel"));
}

TEST(MegakernelManifestKinds, LongRopeIsRead) {
    const Manifest m = parseManifest(longRopeFixtureJson());
    ASSERT_TRUE(m.longRope.has_value());
    EXPECT_EQ(m.longRope->from, 6u);
    EXPECT_EQ(m.longRope->table, "embed");
    EXPECT_EQ(m.longRope->file, "rope_long.bin");
}

TEST(MegakernelManifestKinds, ALongRopeIsRefusedByTheNameOfTheField) {
    const auto parse = [](const std::string& from, const std::string& to) {
        return refusal([&] {
            parseManifest(replaceFirst(longRopeFixtureJson(), from, to));
        });
    };
    EXPECT_THAT(parse(R"("from":6)", R"("from":0)"), HasSubstr("pipeline.long_rope.from: must be 1..max_seq - 1"));
    EXPECT_THAT(parse(R"("from":6)", R"("from":16)"), HasSubstr("pipeline.long_rope.from"));
    EXPECT_THAT(parse(R"("table":"embed")", R"("table":"nope")"), HasSubstr("is not a global of the kernels"));
    EXPECT_THAT(parse(R"("file":"rope_long.bin")", R"("file":"../rope.bin")"), HasSubstr("is not a plain file name"));
    EXPECT_THAT(parse(R"("file":"rope_long.bin")", R"("file":"globals.bin")"), HasSubstr("package's own"));
}

TEST(MegakernelManifestKinds, TheStagesOfAnOptionalFullPrefillAreInThePackageAndNotRun) {
    const auto withStages = replaceFirst(
        replaceFirst(kindsFixtureJson(),
                     R"("prefill_kv_only":true})",
                     R"("prefill_kv_only":true,"prefill_full":{"stages":["pf_a","pf_b"],"max_tokens":4}})"),
        R"("kernels":{)",
        R"("kernels":{"pf_a":{"name":"x"},"pf_b":{},)");
    const Manifest m = parseManifest(withStages);
    EXPECT_EQ(m.decode.name, "decode");
    EXPECT_EQ(m.prefill.name, "prefill");
    // a kernel that no pipeline option names is still refused
    const auto other = replaceFirst(kindsFixtureJson(), R"("kernels":{)", R"("kernels":{"other":{},)");
    EXPECT_THAT(refusal([&] {
                    parseManifest(other);
                }),
                HasSubstr("kernels.other"));
    // the stages have to be listed
    const auto noStages = replaceFirst(kindsFixtureJson(),
                                       R"("prefill_kv_only":true})",
                                       R"("prefill_kv_only":true,"prefill_full":{"max_tokens":4}})");
    EXPECT_THAT(refusal([&] {
                    parseManifest(noStages);
                }),
                HasSubstr("pipeline.prefill_full"));
}

struct KindsRefused {
    const char* what;
    const char* from;
    const char* to;
    const char* mentions;
};

class MegakernelManifestKindsRefused : public ::testing::TestWithParam<KindsRefused> {};

TEST_P(MegakernelManifestKindsRefused, ByTheNameOfTheField) {
    const auto& c = GetParam();
    const auto json = replaceFirst(kindsFixtureJson(), c.from, c.to);
    EXPECT_THAT(refusal([&] {
                    parseManifest(json);
                }),
                HasSubstr(c.mentions))
        << c.what;
}

INSTANTIATE_TEST_SUITE_P(
    Kinds,
    MegakernelManifestKindsRefused,
    ::testing::Values(
        KindsRefused{"a ring window longer than the ring", R"("window":4)", R"("window":9)", "window must be 1..length"},
        KindsRefused{"a ring window of zero", R"("window":4)", R"("window":0)", "window must be 1..length"},
        KindsRefused{"a ring without its length", R"("length":8,)", "", "length"},
        KindsRefused{"a rewind the plugin does not know",
                     R"("rewind":"ring")",
                     R"("rewind":"sometimes")",
                     "must be none or ring"},
        KindsRefused{"a ring on a state that is no ring", R"("rewind":"ring")", R"("rewind":"none")", "has no ring"},
        KindsRefused{"a positional state",
                     R"("name":"k@0","bytes":16,)",
                     R"("name":"k@0","bytes":16,"positions":{},)",
                     "positional state"},
        KindsRefused{"the kv_ring of version 1",
                     R"("prefill_kv_only":true})",
                     R"("prefill_kv_only":true,"kv_ring":{}})",
                     "pipeline.kv_ring"},
        KindsRefused{"a soft cap: the kernel applies it",
                     R"("prefill_kv_only":true})",
                     R"("prefill_kv_only":true,"logit_softcap":2.0})",
                     "pipeline.logit_softcap"},
        KindsRefused{"f16 logits: the kernel writes the final ones",
                     R"("dtype":"f32","bytes":32)",
                     R"("dtype":"f16","bytes":16)",
                     "logits must be"},
        KindsRefused{"prefill_kv_only that is not a boolean",
                     R"("prefill_kv_only":true)",
                     R"("prefill_kv_only":1)",
                     "pipeline.prefill_kv_only"},
        KindsRefused{"a pipeline option the plugin does not know",
                     R"("prefill_kv_only":true)",
                     R"("decode_alt":{})",
                     "pipeline.decode_alt"},
        KindsRefused{"a const fill above 16 bits",
                     R"("fill_u16":15360)",
                     R"("fill_u16":70000)",
                     "fill_u16 at most 0xFFFF"},
        KindsRefused{"a const of an odd number of bytes",
                     R"({"name":"ones","role":"const","bytes":8)",
                     R"({"name":"ones","role":"const","bytes":7)",
                     "an even number of bytes"},
        KindsRefused{"a const without its fill", R"(,"fill_u16":15360)", "", "fill_u16"}));

// ---- model inputs beside the ids (io "input:<port>")

TEST(MegakernelManifest, ReadsTheModelInputsOfTheKernels) {
    const Manifest m = parseManifest(inputFixtureJson());
    ASSERT_EQ(m.inputs.size(), 1u);
    EXPECT_EQ(m.inputs[0].port, kInputPort);
    EXPECT_EQ(m.inputs[0].bind, std::string("input:") + kInputPort);
    EXPECT_EQ(m.inputs[0].dtype, "f16");
    EXPECT_EQ(m.inputs[0].width, kInputWidth);
    EXPECT_EQ(m.inputs[0].rowBytes, kInputWidth * 2u);
    EXPECT_TRUE(parseManifest(fixtureJson()).inputs.empty());
}

TEST(MegakernelManifest, AModelInputOfOneKernelOnlyIsRefused) {
    const auto row = R"({"name":"pli","role":"io","bind":"input:per_layer_inputs","dtype":"f16","bytes":6},)";
    EXPECT_THAT(refusal([&] {
                    parseManifest(replaceFirst(inputFixtureJson(), row, ""));
                }),
                HasSubstr("kernels.decode.params"));
}

TEST(MegakernelManifest, AModelInputBufferOfThePrefillKernelThatIsNotWholeRowsOrTooShortIsRefused) {
    EXPECT_THAT(refusal([] {
                    parseManifest(inputFixtureJson("6", "98"));
                }),
                HasSubstr("a whole number of its rows"));
    EXPECT_THAT(refusal([] {
                    parseManifest(inputFixtureJson("6", "90"));
                }),
                HasSubstr("fewer than limits.max_seq"));
}

TEST(MegakernelManifest, AModelInputOfAnotherDtypeThanTheKernelsIsRefused) {
    EXPECT_THAT(refusal([] {
                    parseManifest(replaceFirst(inputFixtureJson(), R"("dtype":"f16","bytes":6)", R"("dtype":"f64","bytes":6)"));
                }),
                HasSubstr("f16, f32, i32 or u32"));
    EXPECT_THAT(refusal([] {
                    parseManifest(replaceFirst(inputFixtureJson(), R"("bind":"input:per_layer_inputs")", R"("bind":"input:")"));
                }),
                HasSubstr("names no model port"));
}

TEST(MegakernelManifest, TheDecodeAltKernelTakesTheSameModelInputsAsDecode) {
    EXPECT_EQ(parseManifest(decodeAltFixtureJson(inputFixtureJson())).inputs.size(), 1u);
    auto json = decodeAltFixtureJson(inputFixtureJson());
    const std::string row = R"({"name":"pli","role":"io","bind":"input:per_layer_inputs","dtype":"f16","bytes":6},)";
    json.erase(json.find(row, json.find(row) + 1), row.size());  // the second one: the alternative kernel's
    EXPECT_THAT(refusal([&] {
                    parseManifest(json);
                }),
                HasSubstr("kernels.alt"));
}

TEST(MegakernelManifest, ModelInputsWithLongRopeAreRefused) {
    EXPECT_THAT(refusal([] {
                    parseManifest(replaceFirst(
                        inputFixtureJson(),
                        R"("kernels":{)",
                        R"("pipeline":{"type":"llm","long_rope":{"from":6,"table":"embed","file":"rope_long.bin"}},"kernels":{)"));
                }),
                HasSubstr("pipeline.long_rope"));
}

TEST(MegakernelManifest, ThePackagesTokensAreInputIdsOrModelInputsOnly) {
    EXPECT_TRUE(parseManifest(fixtureJson()).hasIds);
    const Manifest noIds = parseManifest(noIdsFixtureJson());
    EXPECT_FALSE(noIds.hasIds);
    EXPECT_EQ(noIds.inputs.size(), 1u);
}

TEST(MegakernelManifest, APackageThatTakesNoTokensAtAllIsRefused) {
    auto json = replaceFirst(fixtureJson(),
                             R"({"name":"ids","role":"io","bind":"input:input_ids","dtype":"u32","bytes":64},)",
                             "");
    json = replaceFirst(json, R"({"name":"token","offset":8,"bytes":4,"bind":"token"},)", "");
    EXPECT_THAT(refusal([&] {
                    parseManifest(json);
                }),
                HasSubstr("takes no tokens"));
}

TEST(MegakernelManifest, TheTokenBindOfDecodeAndTheIdsOfPrefillGoTogether) {
    EXPECT_THAT(refusal([] {
                    parseManifest(replaceFirst(noIdsFixtureJson(),
                                               R"({"name":"mode","offset":16,"bytes":4,"value":1})",
                                               R"({"name":"token","offset":16,"bytes":4,"bind":"token"})"));
                }),
                HasSubstr("has a token bind"));
    EXPECT_THAT(refusal([] {
                    parseManifest(replaceFirst(fixtureJson(), R"("bind":"token")", R"("bind":"n_tokens")"));
                }),
                HasSubstr("needs a token bind"));
}

TEST(MegakernelManifest, TheEarlierTokensAndEmbedsBindsAreGone) {
    EXPECT_THAT(refusal([] {
                    parseManifest(replaceFirst(fixtureJson(), R"("bind":"input:input_ids")", R"("bind":"tokens")"));
                }),
                HasSubstr("is gone"));
    EXPECT_THAT(refusal([] {
                    parseManifest(replaceFirst(inputFixtureJson(), R"("bind":"input:per_layer_inputs")", R"("bind":"embeds")"));
                }),
                HasSubstr("is gone"));
}

}  // namespace
}  // namespace intel_npu::megakernel::test
