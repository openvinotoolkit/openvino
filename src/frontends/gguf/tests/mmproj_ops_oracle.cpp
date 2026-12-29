// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Offline ggml oracle for the multimodal op tests. Link against the pinned ggml CPU libraries.
// Usage: mmproj_ops_oracle <output directory>; writes one raw F32 file per expectation.
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

// Window partition/unpartition and SAM relative positions.
int geometry(const std::filesystem::path& directory) {
    auto* ctx = ggml_init({64 * 1024 * 1024, nullptr, false});
    auto* input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 5, 3, 1);
    for (int i = 0; i < 45; ++i)
        static_cast<float*>(input->data)[i] = std::sin(float(i) * .13f);
    auto* windows = ggml_win_part(ctx, input, 2);
    auto* restored = ggml_win_unpart(ctx, windows, 5, 3, 2);
    // SAM decomposed relative positions: resize a 3-entry [L, C] table to 2 * 3 - 1 rows, gather q - k + 2.
    auto* table = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 3);
    for (int i = 0; i < 12; ++i)
        static_cast<float*>(table->data)[i] = std::sin(float(i) * .37f);
    auto* indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 9);
    for (int q = 0; q < 3; ++q)
        for (int k = 0; k < 3; ++k)
            static_cast<int32_t*>(indices->data)[q * 3 + k] = q - k + 2;
    auto* lengths = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_transpose(ctx, table)), 3, 1, 4);
    auto* resized = ggml_cont(
        ctx,
        ggml_transpose(
            ctx,
            ggml_reshape_2d(ctx, ggml_interpolate(ctx, lengths, 5, 1, 4, 1, GGML_SCALE_MODE_BILINEAR), 5, 4)));
    auto* relative = ggml_get_rows(ctx, resized, indices);
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, restored);
    ggml_build_forward_expand(graph, relative);
    if (ggml_graph_compute_with_ctx(ctx, graph, 2) != GGML_STATUS_SUCCESS)
        return 3;
    const auto save = [&](const char* name, ggml_tensor* t) {
        std::ofstream out(directory / name, std::ios::binary);
        out.write(static_cast<char*>(t->data), ggml_nbytes(t));
    };
    save("window_input.bin", input);
    save("windows.bin", windows);
    save("restored.bin", restored);
    save("relative_table.bin", table);
    save("relative.bin", relative);
    ggml_free(ctx);
    return 0;
}

int quantized_view(const std::filesystem::path& directory) {
    auto* ctx = ggml_init({64 * 1024 * 1024, nullptr, false});
    auto* input = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 64, 4);
    std::vector<float> values(256);
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = 127.f * float(1 + i / 32);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, values.data(), input->data, 0, 4, 64, nullptr);
    std::ofstream source(directory / "view_q8_input.bin", std::ios::binary);
    source.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
    int status = 0;
    for (const size_t offset : {34u, 102u}) {
        auto* view = ggml_view_2d(ctx, input, 32, 2, input->nb[1] * 2, offset);
        auto* output = ggml_cast(ctx, view, GGML_TYPE_F32);
        auto* graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, output);
        if (ggml_graph_compute_with_ctx(ctx, graph, 2) != GGML_STATUS_SUCCESS) {
            status = 3;
            break;
        }
        std::ofstream file(directory / ("view_q8_" + std::to_string(offset) + ".bin"), std::ios::binary);
        file.write(static_cast<char*>(output->data), ggml_nbytes(output));
    }
    ggml_free(ctx);
    return status;
}

// One op per mode: vision/imrope RoPE, antialiased bilinear resize variants, or 2D im2col.
int single_op(const std::string& mode, const std::filesystem::path& output) {
    const bool vision = mode == "vision";
    const bool resize = mode.find("resize") == 0;
    const bool downsample = mode.find("resize_down") == 0;
    const bool corners = mode.find("corners") != std::string::npos;
    const bool im2col = mode.find("im2col") == 0;
    const int image_width = mode == "im2col7" ? 7 : 9;
    const int image_height = image_width == 7 ? 5 : 4;
    auto* ctx = ggml_init({16 * 1024 * 1024, nullptr, true});
    auto* x = im2col   ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, image_width, image_height, 2, 1)
              : resize ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, downsample ? 12 : 3, downsample ? 8 : 2, 2, 1)
                       : ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 3, 2, 1);
    auto* positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 8);
    int vision_sections[4] = {16, 16, 16, 16};
    int text_sections[4] = {8, 7, 9, 8};
    auto* y = im2col   ? ggml_im2col(ctx,
                                   ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 2, 2, 1),
                                   x,
                                   2,
                                   1,
                                   1,
                                   0,
                                   1,
                                   1,
                                   true,
                                   GGML_TYPE_F32)
              : resize ? ggml_interpolate(ctx,
                                          x,
                                          5,
                                          4,
                                          2,
                                          1,
                                          GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ANTIALIAS |
                                              (corners ? GGML_SCALE_FLAG_ALIGN_CORNERS : 0))
                       : ggml_rope_multi(ctx,
                                         x,
                                         positions,
                                         nullptr,
                                         vision ? 32 : 64,
                                         vision ? vision_sections : text_sections,
                                         vision ? GGML_ROPE_TYPE_VISION : GGML_ROPE_TYPE_IMROPE,
                                         32768,
                                         10000.f,
                                         1.f,
                                         0.f,
                                         1.f,
                                         32.f,
                                         1.f);
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto backend = ggml_backend_cpu_init();
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<float> data(ggml_nelements(x));
    for (size_t i = 0; i < data.size(); ++i)
        data[i] = std::sin(float(i) * 0.13f);
    const int32_t pos[8] = {3, 7, 11, 2, 5, 13, 17, 19};
    ggml_backend_tensor_set(x, data.data(), 0, data.size() * sizeof(float));
    ggml_backend_tensor_set(positions, pos, 0, sizeof(pos));
    const auto status = ggml_backend_graph_compute(backend, graph);
    if (status == GGML_STATUS_SUCCESS) {
        data.resize(ggml_nelements(y));
        ggml_backend_tensor_get(y, data.data(), 0, data.size() * sizeof(float));
        std::ofstream out(output, std::ios::binary);
        out.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buffer);
    ggml_backend_free(backend);
    ggml_free(ctx);
    return status == GGML_STATUS_SUCCESS ? 0 : 1;
}

// Multi-section RoPE with YaRN scaling and frequency factors: contiguous MROPE, interleaved IMROPE and vision.
int multi_rope(const std::string& mode, const std::filesystem::path& output) {
    const bool vision = mode == "vision_yarn";
    const bool yarn = mode != "mrope";
    const int n_dims = vision ? 32 : 64;
    auto* ctx = ggml_init({16 * 1024 * 1024, nullptr, true});
    auto* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 3, 2, 1);
    auto* positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 8);
    auto* factors =
        yarn ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32) : nullptr;  // ggml reads one per pair of the 64-wide head
    int sections[4] = {8, 7, 9, 8};
    if (vision)
        sections[0] = sections[1] = sections[2] = sections[3] = 16;
    const int type = vision ? GGML_ROPE_TYPE_VISION : mode == "mrope" ? GGML_ROPE_TYPE_MROPE : GGML_ROPE_TYPE_IMROPE;
    auto* y = ggml_rope_multi(ctx,
                              x,
                              positions,
                              factors,
                              n_dims,
                              sections,
                              type,
                              yarn ? 4096 : 32768,
                              10000.f,
                              yarn ? 0.25f : 1.f,
                              yarn ? 1.f : 0.f,
                              yarn ? 0.9f : 1.f,
                              32.f,
                              1.f);
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto backend = ggml_backend_cpu_init();
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<float> data(ggml_nelements(x));
    for (size_t i = 0; i < data.size(); ++i)
        data[i] = std::sin(float(i) * 0.13f);
    const int32_t pos[8] = {3, 7, 11, 2, 5, 13, 17, 19};
    ggml_backend_tensor_set(x, data.data(), 0, data.size() * sizeof(float));
    ggml_backend_tensor_set(positions, pos, 0, sizeof(pos));
    if (factors) {
        std::vector<float> f(32);
        for (size_t i = 0; i < f.size(); ++i)
            f[i] = 1.f + 0.07f * float(i);
        ggml_backend_tensor_set(factors, f.data(), 0, f.size() * sizeof(float));
    }
    const auto status = ggml_backend_graph_compute(backend, graph);
    if (status == GGML_STATUS_SUCCESS) {
        data.resize(ggml_nelements(y));
        ggml_backend_tensor_get(y, data.data(), 0, data.size() * sizeof(float));
        std::ofstream out(output, std::ios::binary);
        out.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buffer);
    ggml_backend_free(backend);
    ggml_free(ctx);
    return status == GGML_STATUS_SUCCESS ? 0 : 1;
}

// ggml_gated_delta_net_ext replay: GQA (H_v = 4, H_k = 2), two sequences replaying 2 and 1 of 2 pending tokens.
// Input element i of the tensor with index n is gdn_value(n, i); see GatedDeltaNetReplay in test_ops.cpp.
float gdn_value(int tensor, size_t i) {
    const float x = std::sin(float(i) * 0.37f + float(tensor) * 1.3f);
    switch (tensor) {
    case 3:  // g and the gate half of pend_gb: log-decay in [-0.5, -0.1]
        return -0.1f - 0.4f * std::abs(x);
    case 4:  // beta and the beta half of pend_gb
        return 0.2f + 0.6f * std::abs(x);
    default:
        return 0.5f * x;
    }
}

int gdn_replay(const std::string& mode, const std::filesystem::path& output) {
    const bool kda = mode == "gdn_replay_kda";
    const bool keep = mode != "gdn_replay";
    constexpr int64_t S = 4, H_k = 2, H_v = 4, T = 3, n_seqs = 2, n_pend = 2;
    const int64_t g0 = kda ? S : 1;
    auto* ctx = ggml_init({16 * 1024 * 1024, nullptr, true});
    auto* q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, T, n_seqs);
    auto* k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, T, n_seqs);
    auto* v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_v, T, n_seqs);
    auto* g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, g0, H_v, T, n_seqs);
    auto* beta = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H_v, T, n_seqs);
    auto* state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H_v, n_seqs);
    auto* pend_k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, n_pend, n_seqs);
    auto* pend_v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_v, n_pend, n_seqs);
    auto* pend_gb = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, g0, H_v, 2 * n_pend, n_seqs);
    auto* n_rep = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
    auto* y = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, pend_k, pend_v, pend_gb, n_rep, keep);
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto backend = ggml_backend_cpu_init();
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    int index = 0;
    for (auto* t : {q, k, v, g, beta, state, pend_k, pend_v}) {
        std::vector<float> values(ggml_nelements(t));
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = gdn_value(index, i);
        ggml_backend_tensor_set(t, values.data(), 0, values.size() * sizeof(float));
        ++index;
    }
    // pend_gb: per sequence, n_pend gate rows then n_pend beta rows (beta in element 0).
    std::vector<float> gb(ggml_nelements(pend_gb));
    const size_t rows = size_t(g0 * H_v * n_pend);
    for (size_t i = 0; i < gb.size(); ++i) {
        const size_t seq = i / (2 * rows), within = i % (2 * rows);
        gb[i] = within < rows ? gdn_value(3, seq * rows + within) : gdn_value(4, seq * rows + within - rows);
    }
    ggml_backend_tensor_set(pend_gb, gb.data(), 0, gb.size() * sizeof(float));
    const int32_t replayed[n_seqs] = {2, 1};
    ggml_backend_tensor_set(n_rep, replayed, 0, sizeof(replayed));
    const auto status = ggml_backend_graph_compute(backend, graph);
    if (status == GGML_STATUS_SUCCESS) {
        std::vector<float> data(ggml_nelements(y));
        ggml_backend_tensor_get(y, data.data(), 0, data.size() * sizeof(float));
        std::ofstream out(output, std::ios::binary);
        out.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buffer);
    ggml_backend_free(backend);
    ggml_free(ctx);
    return status == GGML_STATUS_SUCCESS ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    const std::filesystem::path directory(argv[1]);
    std::filesystem::create_directories(directory);
    int status = geometry(directory);
    status = status ? status : quantized_view(directory);
    for (const char* mode :
         {"vision", "imrope", "resize", "resize_corners", "resize_down", "resize_down_corners", "im2col7", "im2col9"})
        status = status ? status : single_op(mode, directory / (std::string(mode) + ".bin"));
    for (const char* mode : {"mrope", "imrope_yarn", "vision_yarn"})
        status = status ? status : multi_rope(mode, directory / (std::string(mode) + ".bin"));
    for (const char* mode : {"gdn_replay", "gdn_replay_keep", "gdn_replay_kda"})
        status = status ? status : gdn_replay(mode, directory / (std::string(mode) + ".bin"));
    return status;
}
