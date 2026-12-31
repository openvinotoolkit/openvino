// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "openvino/core/type/element_type.hpp"

namespace ov::intel_cpu {

struct WeightDecompConfig {
    ov::element::Type wei_prc = ov::element::dynamic;
    ov::element::Type dst_prc = ov::element::f32;
    ov::element::Type scale_prc = ov::element::f32;
    ov::element::Type zp_prc = ov::element::f32;
    bool with_scales = false;
    bool is_scalar_scale = false;
    bool with_zp = false;
    bool is_scalar_zp = false;
};

struct WeightDecompCallArgs {
    const void* wei = nullptr;          // [k_size, rowBytes(nb_stride)] prepacked compressed tile
    void* dst = nullptr;                // [k_size, nb_stride] decompressed tile in dst_prc
    const void* scales = nullptr;       // [nb_stride] or [1] in scale_prc
    const void* zero_points = nullptr;  // [nb_stride] or [1] in zp_prc
    size_t k_size = 0;                  // number of K rows to decompress
    size_t n_blocks = 0;                // nb_stride / nAlignment()
};

// Abstract base interface for plugin-side weight decompression codecs.
// Each compressed data type lives in its own isolated implementation file
// and plugs into WeightDecompressionKernel::supports()/create().
class WeightDecompressionKernel {
public:
    explicit WeightDecompressionKernel(WeightDecompConfig cfg) : cfg_(cfg) {}
    virtual ~WeightDecompressionKernel() = default;

    // Required alignment (in elements) along the N (OC) dimension per tile row.
    [[nodiscard]] virtual size_t nAlignment() const = 0;

    // Compressed storage size in bytes for one K-row of `nb_stride` padded elements.
    [[nodiscard]] virtual size_t rowBytes(size_t nb_stride) const = 0;

    // Prepack one [IC, nb] N-tile from plain weights into this codec's optimal layout.
    virtual void packTile(const uint8_t* src,
                          uint8_t* dst,
                          size_t OC,
                          size_t IC,
                          size_t n0,
                          size_t nb,
                          size_t nb_stride,
                          bool nonTransposed) const = 0;

    // Decompress a [k_size, n_blocks * nAlignment()] tile into dst_prc.
    virtual void decompress(const WeightDecompCallArgs& args) const = 0;

    static bool supports(ov::element::Type weiPrc, ov::element::Type dstPrc);
    static std::shared_ptr<WeightDecompressionKernel> create(const WeightDecompConfig& cfg);

protected:
    WeightDecompConfig cfg_;
};

}  // namespace ov::intel_cpu
