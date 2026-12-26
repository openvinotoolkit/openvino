// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Injects target features for the context rows of a DFlash-2 draft, decodes one block
// [anchor, mask...] after them and writes the block logits and the selector lattice.

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "llama-ext.h"
#include "llama.h"

int main(int argc, char** argv) {
    if (argc != 6)
        return 2;
    const std::string features_path = argv[3];
    const int32_t context = std::stoi(argv[4]);
    const int32_t anchor = std::stoi(argv[5]);
    llama_backend_init();
    ggml_backend_dev_t devices[] = {ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr};
    if (!devices[0])
        return 3;
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = 0;
    auto* model = llama_model_load_from_file(argv[1], mp);
    if (!model)
        return 4;
    char value[32]{};
    llama_model_meta_val_str(model, "dflash.block_size", value, sizeof(value));
    const int32_t block = std::stoi(value);
    llama_model_meta_val_str(model, "tokenizer.ggml.mask_token_id", value, sizeof(value));
    const int32_t mask = std::stoi(value);
    const int32_t width = llama_model_n_embd(model);
    const int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::ifstream features_file(features_path, std::ios::binary | std::ios::ate);
    const size_t features_width = size_t(features_file.tellg()) / sizeof(float) / size_t(context);
    features_file.seekg(0);
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto* ctx = llama_init_from_model(model, cp);
    if (!ctx)
        return 5;
    llama_set_embeddings_nextn(ctx, true, false);
    llama_set_causal_attn(ctx, false);

    std::vector<float> features(context * features_width);
    features_file.read(reinterpret_cast<char*>(features.data()), features.size() * sizeof(float));
    auto* injection = llama_batch_ext_init(ctx);
    for (int32_t i = 0; i < context; ++i) {
        const auto index =
            llama_batch_ext_add_embd(injection, 0, {features.data() + i * features_width, 1, features_width});
        const llama_pos position = i;
        llama_batch_ext_set_pos(injection, index, &position);
        llama_batch_ext_set_output_embd(injection, index, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, injection))
        return 6;
    llama_batch_ext_free(injection);

    auto* decoder = llama_batch_ext_init(ctx);
    for (int32_t i = 0; i < block; ++i) {
        const auto index = llama_batch_ext_add_token(decoder, 0, i == 0 ? anchor : mask);
        const llama_pos position = context + i;
        llama_batch_ext_set_pos(decoder, index, &position);
        llama_batch_ext_set_output_logits(decoder, index, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, decoder))
        return 7;
    llama_batch_ext_free(decoder);

    std::ofstream out(argv[2], std::ios::binary);
    const int32_t dimensions[] = {block, vocab, width};
    out.write(reinterpret_cast<const char*>(dimensions), sizeof(dimensions));
    for (int32_t i = 0; i < block; ++i)
        out.write(reinterpret_cast<const char*>(llama_get_logits_ith(ctx, i)), vocab * sizeof(float));
    const float* lattice = llama_get_embeddings_nextn(ctx);
    if (!lattice)
        return 8;
    out.write(reinterpret_cast<const char*>(lattice), size_t(block) * width * sizeof(float));
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return out ? 0 : 9;
}
