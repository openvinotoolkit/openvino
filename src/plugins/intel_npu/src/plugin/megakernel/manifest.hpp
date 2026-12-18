// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace intel_npu::megakernel {

// Where a kernel parameter gets its memory from.
enum class ParamRole {
    Table,    // the session's layer table: the address of every layer's weights and state
    Global,   // a weight of the package that no layer owns
    Scratch,  // memory the sessions share and no launch keeps
    Io        // a buffer of the session that the host reads or writes (tokens, logits)
};

// What a per-layer entry (a column of the layer table) holds.
enum class PerLayerKind { Weight, State };

struct ConfigField {
    std::string name;
    std::string bind;  // "" | n_layers | position | token | n_tokens | want_logits
    std::uint32_t offset = 0;
    bool hasValue = false;  // a constant of the build, written when the kernel is bound
    std::uint32_t value = 0;
};

struct ParamDesc {
    std::string name;
    std::string bind;  // io only: tokens | logits | token_out
    std::string dtype;
    ParamRole role = ParamRole::Scratch;
    std::uint64_t bytes = 0;
};

struct KernelDesc {
    std::string name;
    std::uint32_t configBytes = 0;
    std::vector<ConfigField> config;
    std::vector<ParamDesc> params;

    const ConfigField* configBind(const std::string& bind) const;
    const ParamDesc* ioBind(const std::string& bind) const;
    // What a launch passes: the config block, the params, the status area.
    std::size_t launchParameters() const {
        return params.size() + 2;
    }
};

// A paged state column (a KV cache): the column is the page directory, 2 u32 per page; a page is kBytes of K then
// vBytes of V (contiguous).
struct PagesDesc {
    std::uint32_t page = 0;  // positions per page
    std::uint32_t maxPages = 0;
    std::uint64_t kBytes = 0;
    std::uint64_t vBytes = 0;
};

struct PerLayerDesc {
    std::string name;
    PerLayerKind kind = PerLayerKind::Weight;
    std::uint64_t bytes = 0;
    bool paged = false;
    PagesDesc pages;
};

struct LayerKindDesc {
    std::string name;
    std::uint32_t id = 0;
    std::vector<std::size_t> perLayer;  // indices into Manifest::perLayer
};

// A weight the package provides: a global (layer < 0) or one layer's table column.
struct WeightDesc {
    std::string name;
    int layer = -1;
    std::uint64_t bytes = 0;
};

struct PackageDesc {
    std::string index;
    std::string globals;
    std::uint64_t alignment = 0;
    std::vector<std::string> layers;
};

// The model.json of a package (written by the package exporter of the npu_dsl repository), validated. Only what a language model with a prefill
// and a decode kernel, one layer table and a paged KV cache needs; anything else is refused by name.
struct Manifest {
    std::string name;
    std::string deviceKey;
    std::uint32_t tiles = 0;
    std::uint32_t shavesPerTile = 0;
    std::uint32_t workers = 0;
    std::uint32_t cmxBudgetBytes = 0;  // the CMX the kernels were planned with
    // The first hardware barrier the kernels program themselves (model.json target.first_kernel_barrier, required): the
    // NPU compiler keeps the ones below it. 0: the kernels program none, the compiler owns all.
    std::uint32_t firstKernelBarrier = 0;
    std::uint32_t statusSlotBytes = 0;
    std::uint32_t statusProfileBytes = 0;
    std::uint32_t statusTraceBytes = 0;
    std::uint32_t statusOk = 0;
    std::uint32_t vocab = 0;
    std::uint32_t maxSeq = 0;
    std::uint32_t maxTokens = 0;
    std::uint32_t logitsRows = 0;
    std::uint32_t headerWords = 0;
    std::vector<PerLayerDesc> perLayer;
    std::vector<LayerKindDesc> layerKinds;
    std::vector<std::size_t> layers;  // the kind of every layer
    KernelDesc decode;
    KernelDesc prefill;
    PackageDesc package;
    std::map<std::string, std::uint64_t> globals;  // name -> bytes, union of both kernels
    std::vector<WeightDesc> weights;               // globals first, then the layers' per-layer weights in table order

    std::uint32_t nLayers() const {
        return static_cast<std::uint32_t>(layers.size());
    }
    std::uint32_t rowWords() const {
        return headerWords + 2 * static_cast<std::uint32_t>(perLayer.size());
    }
    // The tokens one prefill launch takes
    std::uint32_t prefillTokens() const;
};

// Throws (naming the field) when the text is not a manifest this plugin can run.
Manifest parseManifest(const std::string& text);

}  // namespace intel_npu::megakernel
