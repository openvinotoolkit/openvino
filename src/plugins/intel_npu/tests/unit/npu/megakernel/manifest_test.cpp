// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// parseManifest() on the model.json of a package: what it reads, and that each thing the plugin cannot run is refused
// by the field's name. These tests run on the host with no NPU.

#include "megakernel/manifest.hpp"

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
    EXPECT_EQ(m.nLayers(), kLayers);
    EXPECT_EQ(m.rowWords(), 5u);

    ASSERT_EQ(m.perLayer.size(), 2u);
    EXPECT_EQ(m.perLayer[0].name, "wq");
    EXPECT_EQ(m.perLayer[0].kind, PerLayerKind::Weight);
    EXPECT_FALSE(m.perLayer[0].paged);
    EXPECT_EQ(m.perLayer[1].kind, PerLayerKind::State);
    ASSERT_TRUE(m.perLayer[1].paged);
    EXPECT_EQ(m.perLayer[1].pages.page, kPage);
    EXPECT_EQ(m.perLayer[1].pages.maxPages, kMaxPages);
    EXPECT_EQ(m.perLayer[1].pages.kBytes + m.perLayer[1].pages.vBytes, std::uint64_t(kPageBytes));
    ASSERT_EQ(m.layerKinds.size(), 1u);
    EXPECT_EQ(m.layerKinds[0].id, kKindId);
    EXPECT_EQ(m.layers, (std::vector<std::size_t>{0, 0}));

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
        Refused{"a state that is not paged",
                R"(,"pages":{"page":4,"max_pages":4,"k_bytes":16,"v_bytes":16})",
                "",
                "only a paged state"},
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
                "must be table, global, scratch or io"},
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

}  // namespace
}  // namespace intel_npu::megakernel::test
