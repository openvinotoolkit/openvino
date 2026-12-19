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
    EXPECT_EQ(m.table.nLayers(), kLayers);
    EXPECT_EQ(m.table.rowWords(), 5u);

    ASSERT_EQ(m.table.perLayer.size(), 2u);
    EXPECT_EQ(m.table.perLayer[0].name, "wq");
    EXPECT_EQ(m.table.perLayer[0].kind, PerLayerKind::Weight);
    EXPECT_FALSE(m.table.perLayer[0].paged);
    EXPECT_EQ(m.table.perLayer[1].kind, PerLayerKind::State);
    ASSERT_TRUE(m.table.perLayer[1].paged);
    EXPECT_EQ(m.table.perLayer[1].pages.page, kPage);
    EXPECT_EQ(m.table.perLayer[1].pages.maxPages, kMaxPages);
    EXPECT_EQ(m.table.perLayer[1].pages.kBytes + m.table.perLayer[1].pages.vBytes, std::uint64_t(kPageBytes));
    ASSERT_EQ(m.table.layerKinds.size(), 1u);
    EXPECT_EQ(m.table.layerKinds[0].id, kKindId);
    EXPECT_EQ(m.table.layers, (std::vector<std::size_t>{0, 0}));

    // the globals come first, then each layer's weights in table order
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
    ASSERT_NE(m.prefill.ioBind("tokens"), nullptr);
    EXPECT_EQ(m.prefill.ioBind("tokens")->bytes, 16u);
    EXPECT_EQ(m.package.alignment, 64u);
    EXPECT_EQ(m.package.layers.size(), 2u);
}

TEST(MegakernelManifest, ConstantConfigFieldsAreKept) {
    const Manifest m = parseManifest(fixtureJson());
    ASSERT_EQ(m.decode.config.size(), 5u);
    EXPECT_TRUE(m.decode.config[4].hasValue);
    EXPECT_EQ(m.decode.config[4].value, 1u);
    EXPECT_TRUE(m.prefill.config[3].hasValue);
    EXPECT_EQ(m.prefill.config[3].value, 2u);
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
    const auto narrow = replaceAll(partial, R"("bytes":32})", R"("bytes":16})");
    // the kv column also says "bytes":32 but is followed by ",": only the logits params end the object there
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
        Refused{"another version", R"("version":1)", R"("version":2)", "version"},
        Refused{"workers that are not tiles x shaves", R"("workers":2)", R"("workers":3)", "tiles/shaves_per_tile"},
        Refused{"no CMX budget", R"("cmx_budget_bytes":65536,)", "", "cmx_budget_bytes"},
        Refused{"a status slot too small", R"("slot_bytes":16)", R"("slot_bytes":8)", "slot_bytes"},
        Refused{"logits_rows above the vocabulary",
                R"("max_tokens":16})",
                R"("max_tokens":16,"logits_rows":9})",
                "logits_rows"},
        Refused{"layers that share a KV cache", R"("name":"tiny",)", R"("name":"tiny","kv_source":{},)", "kv_source"},
        Refused{"a pipeline beyond a plain llm",
                R"("name":"tiny",)",
                R"("name":"tiny","pipeline":{"draft":1},)",
                "pipeline.draft"},
        Refused{"a positional state",
                R"("name":"kv","role":"state")",
                R"("name":"kv","role":"state","positions":{})",
                "positional state"},
        Refused{"a directory of another size", R"("bytes":32,"pages")", R"("bytes":40,"pages")", "max_pages x 8"},
        Refused{"a page with a zero field", R"("k_bytes":16)", R"("k_bytes":0)", "every field must be nonzero"},
        Refused{"a layer of an unknown kind", R"("layers":["L","L"])", R"("layers":["L","M"])", "unknown layer kind"},
        Refused{"fewer layers than rows", R"("layers":["L","L"])", R"("layers":["L"])", "one entry per table row"},
        Refused{"a kind of an unknown column",
                R"("columns":["wq","kv"])",
                R"("columns":["wq","nope"])",
                "unknown column"},
        Refused{"a layer table of another size",
                R"("role":"table","bytes":40)",
                R"("role":"table","bytes":44)",
                "rows x row_words"},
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
                "must be table, global, scratch, ones or io"},
        Refused{"two kernels of one name", R"("name":"decode")", R"("name":"prefill")", "distinct"},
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

// ---- layer kinds with a table each, shared state, flat state, ones and the pipeline options

TEST(MegakernelManifestKinds, TheKindsFixtureIsRead) {
    const Manifest m = parseManifest(kindsFixtureJson());
    ASSERT_TRUE(m.table.kindTables());
    ASSERT_EQ(m.table.layerKinds.size(), 2u);
    EXPECT_EQ(m.table.layerKinds[0].table, "tabA");
    EXPECT_EQ(m.table.layerKinds[1].table, "tabB");
    EXPECT_EQ(m.table.rowWords(0), kTableAWords);
    EXPECT_EQ(m.table.rowWords(1), kTableBWords);
    EXPECT_EQ(m.table.kvSource, (std::vector<std::size_t>{0, 1, 0}));
    // a column is the column of its own kind: wq of A and wq of B are two columns of two sizes
    ASSERT_EQ(m.table.perLayer.size(), 5u);
    EXPECT_EQ(m.table.perLayer[1].scope, "A");
    EXPECT_EQ(m.table.perLayer[4].scope, "B");
    EXPECT_EQ(m.table.perLayer[1].bytes, 16u);
    EXPECT_EQ(m.table.perLayer[4].bytes, 32u);
    EXPECT_FALSE(m.table.perLayer[1].paged);
    EXPECT_EQ(m.decode.params[4].role, ParamRole::Ones);
    EXPECT_EQ(m.statusCmx, 3u);
    EXPECT_TRUE(m.prefillKvOnly);
    EXPECT_FLOAT_EQ(m.logitSoftcap, 2.0f);
    ASSERT_EQ(m.table.kvRing.count("k"), 1u);
    EXPECT_EQ(m.table.kvRing.at("k").length, 8u);
    EXPECT_EQ(m.table.kvRing.at("k").window, 4u);
    // the weights a layer has are those of its kind: layer 1 (B) has nb, layers 0 and 2 (A) do not
    std::size_t nb = 0;
    for (const auto& w : m.weights) {
        nb += w.name == "nb" ? 1 : 0;
    }
    EXPECT_EQ(nb, 1u);
}

TEST(MegakernelManifestKinds, OneTableKeepsItsRowOfEveryColumn) {
    EXPECT_FALSE(parseManifest(fixtureJson()).table.kindTables());
    EXPECT_EQ(parseManifest(fixtureJson()).table.kvSource, (std::vector<std::size_t>{0, 1}));
    EXPECT_FALSE(parseManifest(fixtureJson()).prefillKvOnly);
    EXPECT_EQ(parseManifest(fixtureJson()).logitSoftcap, 0.0f);
}

TEST(MegakernelManifestKinds, AStateThatIsNotPagedIsRead) {
    const auto flat = replaceFirst(fixtureJson(), R"(,"pages":{"page":4,"max_pages":4,"k_bytes":16,"v_bytes":16})", "");
    const Manifest m = parseManifest(flat);
    EXPECT_FALSE(m.table.perLayer[1].paged);
}

TEST(MegakernelManifestKinds, PagedColumnsOfSeveralKindsAreReadWhenTheirPagesAreAlike) {
    const Manifest m = parseManifest(pagedKindsFixtureJson());
    std::size_t paged = 0;
    for (const auto& c : m.table.perLayer) {
        paged += c.paged ? 1 : 0;
    }
    EXPECT_EQ(paged, 2u);
}

TEST(MegakernelManifestKinds, AKindWithItsOwnHeaderAndFileTagIsReadAndMayShareAnId) {
    const Manifest m = parseManifest(headerKindFixtureJson());
    ASSERT_EQ(m.table.layerKinds.size(), 2u);
    EXPECT_TRUE(m.table.layerKinds[0].header.empty());
    EXPECT_EQ(m.table.layerKinds[0].tag(), "L");
    EXPECT_EQ(m.table.layerKinds[1].header, (std::vector<std::uint32_t>{9}));
    EXPECT_EQ(m.table.layerKinds[1].id, m.table.layerKinds[0].id);
    EXPECT_EQ(m.table.layerKinds[1].tag(), "L") << "the file tag, not the name";
}

TEST(MegakernelManifestKinds, AHeaderIsRefusedByTheNameOfTheField) {
    EXPECT_THAT(refusal([] {
                    parseManifest(replaceFirst(headerKindFixtureJson(), R"("header":[9])", R"("header":[9,1])"));
                }),
                HasSubstr("kinds.L2.header: must have table.header_words (1) words"));
    EXPECT_THAT(refusal([] {
                    parseManifest(replaceFirst(headerKindFixtureJson(), R"("header":[9],)", ""));
                }),
                HasSubstr("duplicate kind id"))
        << "only a kind with a header may share an id";
    EXPECT_THAT(refusal([] {
                    parseManifest(replaceFirst(headerKindFixtureJson(), R"("file_tag":"L")", R"("file_tag":"")"));
                }),
                HasSubstr("file_tag"));
    EXPECT_THAT(refusal([] {
                    parseManifest(replaceFirst(kindsFixtureJson(),
                                               R"({"name":"A","id":1,"table":"tabA",)",
                                               R"({"name":"A","id":1,"table":"tabA","header":[5],)"));
                }),
                HasSubstr("kinds.A.header: a kind with a table of its own has no header words"));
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

TEST(MegakernelManifestKinds, PagedColumnsWithDifferentPagesAreRefusedByName) {
    const auto json = replaceFirst(pagedKindsFixtureJson(),
                                   R"("kind":"B","pages":{"page":4,"max_pages":4)",
                                   R"("kind":"B","pages":{"page":8,"max_pages":4)");
    EXPECT_THAT(refusal([&] {
                    parseManifest(json);
                }),
                HasSubstr("same pages as k"));
}

TEST(MegakernelManifestKinds, TheStagesOfAnOptionalFullPrefillAreInThePackageAndNotRun) {
    const auto withStages = replaceFirst(
        replaceFirst(kindsFixtureJson(),
                     R"("prefill_kv_only":true,)",
                     R"("prefill_kv_only":true,"prefill_full":{"stages":["pf_a","pf_b"],"max_tokens":4},)"),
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
                                       R"("prefill_kv_only":true,)",
                                       R"("prefill_kv_only":true,"prefill_full":{"max_tokens":4},)");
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
        KindsRefused{"a layer that shares the state of a later one",
                     R"("kv_source":[0,1,0])",
                     R"("kv_source":[2,1,0])",
                     "comes later"},
        KindsRefused{"a kv_source of another length",
                     R"("kv_source":[0,1,0])",
                     R"("kv_source":[0,1])",
                     "one entry per layer"},
        KindsRefused{"a layer that shares a state of another size",
                     R"("kv_source":[0,1,0])",
                     R"("kv_source":[0,1,1])",
                     "no state k of the same size"},
        KindsRefused{"a kv_source that is not a list", R"("kv_source":[0,1,0])", R"("kv_source":1)", "kv_source"},
        KindsRefused{"a ring of a column that does not exist",
                     R"("kv_ring":{"k":)",
                     R"("kv_ring":{"nope":)",
                     "pipeline.kv_ring.nope"},
        KindsRefused{"a ring of a weight", R"("kv_ring":{"k":)", R"("kv_ring":{"wq":)", "is not a state column"},
        KindsRefused{"a ring window longer than the ring",
                     R"("window":4)",
                     R"("window":9)",
                     "window must be 1..length"},
        KindsRefused{"a ring window of zero", R"("window":4)", R"("window":0)", "window must be 1..length"},
        KindsRefused{"a soft cap of zero", R"("logit_softcap":2.0)", R"("logit_softcap":0)", "pipeline.logit_softcap"},
        KindsRefused{"a soft cap that is a string",
                     R"("logit_softcap":2.0)",
                     R"("logit_softcap":"2")",
                     "pipeline.logit_softcap"},
        KindsRefused{"prefill_kv_only that is not a boolean",
                     R"("prefill_kv_only":true)",
                     R"("prefill_kv_only":1)",
                     "pipeline.prefill_kv_only"},
        KindsRefused{"a pipeline option the plugin does not know",
                     R"("prefill_kv_only":true)",
                     R"("decode_alt":{})",
                     "pipeline.decode_alt"},
        KindsRefused{"a kind with no table of its own", R"("table":"tabB",)", "", "every kind has its own table"},
        KindsRefused{"two kinds that name one table",
                     R"("table":"tabB")",
                     R"("table":"tabA")",
                     "two kinds name one table"},
        KindsRefused{"a table that has no room for its layers",
                     R"({"name":"tabA","role":"table","bytes":40})",
                     R"({"name":"tabA","role":"table","bytes":20})",
                     "no room for its 2 layers"},
        KindsRefused{"a table that is not a whole number of rows",
                     R"({"name":"tabB","role":"table","bytes":28})",
                     R"({"name":"tabB","role":"table","bytes":30})",
                     "whole number of rows"},
        KindsRefused{"a table parameter that no kind names",
                     R"({"name":"tabB","role":"table","bytes":28})",
                     R"({"name":"tabZ","role":"table","bytes":28})",
                     "is not the table of any layer kind"},
        KindsRefused{"ones that are not whole f16 values",
                     R"({"name":"ones","role":"ones","bytes":8})",
                     R"({"name":"ones","role":"ones","bytes":7})",
                     "whole f16 values"},
        KindsRefused{"a column of every kind and a column of one kind with one name",
                     R"({"name":"nb","role":"weight","bytes":16,"kind":"B"})",
                     R"({"name":"wq","role":"weight","bytes":16})",
                     "share the name"},
        KindsRefused{"a column of one kind twice",
                     R"({"name":"nb","role":"weight","bytes":16,"kind":"B"})",
                     R"({"name":"wq","role":"weight","bytes":16,"kind":"B"})",
                     "duplicate column"}));

}  // namespace
}  // namespace intel_npu::megakernel::test
