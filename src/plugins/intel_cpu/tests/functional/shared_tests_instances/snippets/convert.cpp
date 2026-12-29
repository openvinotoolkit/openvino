// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "snippets/convert.hpp"
#include "common_test_utils/test_constants.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "utils.hpp"

namespace ov {
namespace test {
namespace snippets {
namespace {

#if defined(OPENVINO_ARCH_X86_64)
const bool snippets_available = ov::with_cpu_x86_avx2();
#else
const bool snippets_available = true;
#endif

enum class ConvertKind { Plain, Input, Output, Stub };

std::vector<ConvertParams> convertParams(const std::vector<std::vector<InputShape>>& shapes,
                                         const std::vector<std::tuple_element_t<1, ConvertParams>>& typesList,
                                         ConvertKind kind) {
    bool useSnippets = true;
#if defined(OPENVINO_ARCH_X86_64)
    useSnippets = ov::with_cpu_x86_avx2();
#endif
    std::vector<ConvertParams> params;
    for (const auto& shape : shapes) {
        for (const auto& types : typesList) {
            size_t nodes = 1;
            if (!useSnippets) {
                const bool integerInput = types.first[0] == ov::element::i8 || types.first[0] == ov::element::u8;
                const bool halfOutput = types.second[0] == ov::element::f16;
                switch (kind) {
                case ConvertKind::Plain:
                    nodes = integerInput && halfOutput ? 2 : 1;
                    break;
                case ConvertKind::Input:
                    nodes = 2 + (halfOutput ? (integerInput ? 2 : 1) : 0);
                    break;
                case ConvertKind::Output:
                    nodes = (integerInput ? 5 : 2) + (types.first[0] == ov::element::f16) +
                            (integerInput && halfOutput);
                    break;
                case ConvertKind::Stub:
                    nodes = (integerInput ? 4 : 3) + halfOutput;
                    break;
                }
            }
            params.emplace_back(shape, types, nodes, useSnippets ? 1 : 0, ov::test::utils::DEVICE_CPU);
        }
    }
    return params;
}

static std::vector<std::pair<std::vector<ov::element::Type>, std::vector<ov::element::Type>>> getTypesConvert() {
    std::vector<std::pair<std::vector<ov::element::Type>, std::vector<ov::element::Type>>> types = {
        { { ov::element::f32 }, { ov::element::f16 } },
        { { ov::element::f32 }, { ov::element::i8 } },
        { { ov::element::f32 }, { ov::element::u8 } },

        { { ov::element::f16 }, { ov::element::f32 } },
        { { ov::element::f16 }, { ov::element::i8 } },
        { { ov::element::f16 }, { ov::element::u8 } },

        { { ov::element::i8 }, { ov::element::f32 } },
        { { ov::element::i8 }, { ov::element::f16 } },
        { { ov::element::i8 }, { ov::element::u8 } },

        { { ov::element::u8 }, { ov::element::f32 } },
        { { ov::element::u8 }, { ov::element::f16 } },
        { { ov::element::u8 }, { ov::element::i8 } },
    };

    types.push_back({{ ov::element::f32 }, { ov::element::bf16 }});
    types.push_back({{ ov::element::f16 }, { ov::element::bf16 }});
    types.push_back({{ ov::element::bf16 }, { ov::element::f32 }});
    types.push_back({{ ov::element::bf16 }, { ov::element::i8 }});
    types.push_back({{ ov::element::bf16 }, { ov::element::u8 }});
    types.push_back({{ ov::element::bf16 }, { ov::element::f16 }});
    types.push_back({{ ov::element::i8 }, { ov::element::bf16 }});
    types.push_back({{ ov::element::u8 }, { ov::element::bf16 }});

    return types;
}

static std::vector<std::vector<ov::test::InputShape>> getInputShapesConvert() {
    std::vector<std::vector<ov::test::InputShape>> shapes = {
        { {{}, {{2, 16}}} },
        { {{}, {{5, 7}}} },
        { {{}, {{2, 12, 1}}} },
        { {{{1, 6}, 6}, {{6, 6}, {1, 6}, {6, 6}}} },
    };

    shapes.push_back({ {{-1, -1}, {{2, 16}, {2, 8}, {2, 16}}} });
    shapes.push_back({ {{{1, 5}, 5}, {{5, 5}, {1, 5}, {5, 5}}} });
    shapes.push_back({ {{{1, 10}, {4, 12}, {1, 2}}, {{2, 12, 1}, {4, 4, 2}, {2, 12, 1}}} });

    return shapes;
}

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_Convert, Convert,
             ::testing::ValuesIn(convertParams(getInputShapesConvert(), getTypesConvert(), ConvertKind::Plain)),
             Convert::getTestCaseName);

static std::vector<std::pair<std::vector<ov::element::Type>, std::vector<ov::element::Type>>> getTypesConvertInput() {
    std::vector<std::pair<std::vector<ov::element::Type>, std::vector<ov::element::Type>>> types = {
        { { ov::element::f32 }, { ov::element::f16 } },

        { { ov::element::f16 }, { ov::element::f32 } },

        { { ov::element::i8 }, { ov::element::f32 } },
        { { ov::element::i8 }, { ov::element::f16 } },

        { { ov::element::u8 }, { ov::element::f32 } },
        { { ov::element::u8 }, { ov::element::f16 } },
    };

    types.push_back({{ ov::element::f32 }, { ov::element::bf16 }});
    types.push_back({{ ov::element::bf16 }, { ov::element::f32 }});
    types.push_back({{ ov::element::i8 }, { ov::element::bf16 }});
    types.push_back({{ ov::element::u8 }, { ov::element::bf16 }});

    return types;
}

static std::vector<std::vector<ov::test::InputShape>> getInputShapesConvertInput() {
    std::vector<std::vector<ov::test::InputShape>> shapes = {
        { {{}, {{2, 16}}}, {{}, {{1, 16}}} },
        { {{}, {{5, 18}}}, {{}, {{5, 1}}} },
        { {{}, {{3, 1}}}, {{}, {{3, 21}}} },
        { {{{1, 6}, 6}, {{6, 6}, {1, 6}, {6, 6}}}, {{{1, 6}, 6}, {{1, 6}, {6, 6}, {1, 6}}} },
    };

    shapes.push_back({ {{-1, -1}, {{2, 16}, {1, 16}, {2, 16}}}, {{-1, -1}, {{1, 16}, {2, 16}, {1, 16}}} });
    shapes.push_back({ {{5, -1}, {{5, 18}, {5, 1}, {5, 18}}}, {{-1, 1}, {{5, 1}, {1, 1}, {5, 1}}} });
    shapes.push_back({ {{{1, 4}, {1, 8}}, {{3, 1}, {4, 8}, {3, 1}}}, {{{1, 4}, {8, 21}}, {{3, 21}, {1, 8}, {3, 21}}} });

    return shapes;
}

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_ConvertInput, ConvertInput,
             ::testing::ValuesIn(convertParams(getInputShapesConvertInput(), getTypesConvertInput(), ConvertKind::Input)),
             Convert::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_ConvertOutput, ConvertOutput,
             ::testing::ValuesIn(convertParams(getInputShapesConvertInput(), getTypesConvertInput(), ConvertKind::Output)),
             Convert::getTestCaseName);

static std::vector<std::pair<std::vector<ov::element::Type>, std::vector<ov::element::Type>>> getTypesConvertStub() {
    std::vector<std::pair<std::vector<ov::element::Type>, std::vector<ov::element::Type>>> types = {
        { { ov::element::i8 }, { ov::element::f32 } },
        { { ov::element::i8 }, { ov::element::f16 } },

        { { ov::element::u8 }, { ov::element::f32 } },
        { { ov::element::u8 }, { ov::element::f16 } },
    };

    types.push_back({{ ov::element::i8 }, { ov::element::bf16 }});
    types.push_back({{ ov::element::u8 }, { ov::element::bf16 }});

    return types;
}

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_ConvertStub, ConvertStub,
             ::testing::ValuesIn(convertParams(getInputShapesConvertInput(), getTypesConvertStub(), ConvertKind::Stub)),
             Convert::getTestCaseName);

const std::vector<std::pair<std::vector<ov::element::Type>, std::vector<ov::element::Type>>> types_ConvertPartialInputsAndResults = {
        { { ov::element::i8, ov::element::i8, ov::element::f32 }, { ov::element::f32, ov::element::i8 } },
};

static std::vector<std::vector<ov::test::InputShape>> getInputShapesConvertPartialInputsAndResults() {
    std::vector<std::vector<ov::test::InputShape>> shapes = {
        { {{}, {{2, 16}}}, {{}, {{1, 16}}}, {{}, {{1, 1}}} },
        { {{}, {{5, 18}}}, {{}, {{5, 1}}}, {{}, {{1, 18}}} },
        { {{}, {{3, 1}}}, {{}, {{3, 21}}}, {{}, {{3, 1}}} },
        { {{{1, 3}, 4}, {{1, 4}, {2, 4}, {3, 4}}}, {{{1, 3}, 4}, {{3, 4}, {2, 4}, {3, 4}}}, {{{1, 3}, 4}, {{1, 4}, {1, 4}, {3, 4}}} },
    };

    shapes.push_back({ {{-1, -1}, {{3, 1}, {2, 4}, {3, 1}}}, {{{1, 3}, -1}, {{3, 21}, {2, 1}, {3, 21}}}, {{{1, 3}, {1, 2}}, {{3, 1}, {1, 1}, {3, 1}}} });

    return shapes;
}

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_ConvertPartialInputsAndResults, ConvertPartialInputsAndResults,
                         ::testing::Combine(
                                 ::testing::ValuesIn(getInputShapesConvertPartialInputsAndResults()),
                                 ::testing::ValuesIn(types_ConvertPartialInputsAndResults),
                                 ::testing::Values(snippets_available ? 2 : 7),
                                 ::testing::Values(snippets_available ? 1 : 0),
                                 ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         Convert::getTestCaseName);

const std::vector<std::pair<std::vector<ov::element::Type>, std::vector<ov::element::Type>>> types_ConvertMany = {
        { { ov::element::f32, ov::element::u8}, {} },
        { { ov::element::f32, ov::element::u8, ov::element::i8 }, {} },
        { { ov::element::f32, ov::element::f32, ov::element::i8, ov::element::i8 }, {} },
};

static std::vector<std::vector<ov::test::InputShape>> getInputShapesConvertManyOnInputs() {
    std::vector<std::vector<ov::test::InputShape>> shapes = {
        { {{}, {{5, 5, 5, 5}}} },
        { {{{3, 5}, {3, 5}, {3, 5}, 5}, {{5, 5, 5, 5}, {3, 3, 3, 5}, {5, 5, 5, 5}}} }
    };

    // Add dynamic shapes for all platforms
    shapes.push_back({ {{-1, -1, -1, -1}, {{5, 5, 5, 5}, {3, 3, 3, 3}, {5, 5, 5, 5}}} });

    return shapes;
}

std::vector<ConvertParams> convertManyParams(bool onInputs) {
    std::vector<ConvertParams> params;
    for (const auto& shape : getInputShapesConvertManyOnInputs()) {
        for (const auto& types : types_ConvertMany) {
            const size_t nodes = snippets_available ? 1 : (types.first.size() == 3 ? 3 : 2) + (onInputs ? 2 : 0);
            params.emplace_back(shape, types, nodes, snippets_available ? 1 : 0, ov::test::utils::DEVICE_CPU);
        }
    }
    return params;
}

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_ConvertManyOnInputs,
                         ConvertManyOnInputs,
                         ::testing::ValuesIn(convertManyParams(true)),
                         [](const auto& info) {
                             auto originalInfo = info;
                             std::get<2>(originalInfo.param) = 1;
                             std::get<3>(originalInfo.param) = 1;
                             return Convert::getTestCaseName(originalInfo);
                         });

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_ConvertManyOnOutputs,
                         ConvertManyOnOutputs,
                         ::testing::ValuesIn(convertManyParams(false)),
                         [](const auto& info) {
                             auto originalInfo = info;
                             std::get<2>(originalInfo.param) = 1;
                             std::get<3>(originalInfo.param) = 1;
                             return Convert::getTestCaseName(originalInfo);
                         });

const std::vector<std::pair<std::vector<ov::element::Type>, std::vector<ov::element::Type>>> types_ConvertManyIO = {
        { { ov::element::f32, ov::element::u8}, {ov::element::i8} },
        { { ov::element::f32, ov::element::u8, ov::element::i8 }, { ov::element::u8, ov::element::i8, ov::element::f32, ov::element::f32 } },
};

std::vector<ConvertParams> convertManyIOParams() {
    std::vector<ConvertParams> params;
    for (const auto& shape : getInputShapesConvertManyOnInputs()) {
        for (const auto& types : types_ConvertManyIO) {
            const size_t nodes = snippets_available ? 1 : (types.first.size() == 2 ? 2 : 4);
            params.emplace_back(shape, types, nodes, snippets_available ? 1 : 0, ov::test::utils::DEVICE_CPU);
        }
    }
    return params;
}

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_ConvertManyOnInputOutput, ConvertManyOnInputOutput,
                         ::testing::ValuesIn(convertManyIOParams()),
                         Convert::getTestCaseName);

} // namespace
} // namespace snippets
} // namespace test
} // namespace ov
