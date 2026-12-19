// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace intel_npu::megakernel {

// Where a kernel parameter gets its memory from.
enum class ParamRole {
    Table,    // a layer table: the address of every layer's weights and state (one, or one per layer kind)
    Global,   // a weight of the package that no layer owns
    Scratch,  // memory the sessions share and no launch keeps
    Io,       // a buffer of the session that the host reads or writes (tokens, logits)
    Ones      // f16 1.0 in every element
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
    std::string bind;  // io only: tokens | embeds | logits | token_out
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
    std::string scope;  // the layer kind that has this column; empty: every kind that names it shares it
    PerLayerKind kind = PerLayerKind::Weight;
    std::uint64_t bytes = 0;
    bool paged = false;
    PagesDesc pages;
};

struct LayerKindDesc {
    std::string name;
    std::uint32_t id = 0;
    std::string table;                  // the table parameter of the kind's own layer table; empty: one table for all
    std::vector<std::uint32_t> header;  // the header words of the kind's rows of the one table; empty: word 0 is `id`
    std::string fileTag;                // what the package's kinds file calls a layer of this kind; empty: `name`
    std::vector<std::size_t> perLayer;  // indices into LayerTable::perLayer
    const std::string& tag() const {
        return fileTag.empty() ? name : fileTag;
    }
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
    std::string kinds;  // optional: a file that names the kind (and the KV source) of every layer, checked at load
    std::uint64_t alignment = 0;
    std::vector<std::string> layers;
};

// A state ring: the sliding window of a cache that keeps `length` positions and reads the last `window` of them.
struct KvRing {
    std::uint64_t length = 0;
    std::uint64_t window = 0;
};

// The layer table of the layer-table kernel contract (contracts/table/): the columns every layer has (weights and
// state), the kinds of layer, and which kind each layer is. Nothing else in the Manifest depends on it.
struct LayerTable {
    std::uint32_t headerWords = 0;
    std::vector<PerLayerDesc> perLayer;
    std::vector<LayerKindDesc> layerKinds;
    std::vector<std::size_t> layers;       // the kind of every layer
    std::vector<std::size_t> kvSource;     // the layer whose state a layer uses: itself, or an earlier one that shares
    std::map<std::string, KvRing> kvRing;  // pipeline.kv_ring: the state columns that are rings, by name

    std::uint32_t nLayers() const {
        return static_cast<std::uint32_t>(layers.size());
    }
    // Every kind has its own layer table, a row per layer of the kind; else one table has a row per layer.
    bool kindTables() const {
        return !layerKinds.empty() && !layerKinds.front().table.empty();
    }
    // The words of a row of the one layer table (every column), or of the table of a kind.
    std::uint32_t rowWords() const {
        return headerWords + 2 * static_cast<std::uint32_t>(perLayer.size());
    }
    std::uint32_t rowWords(std::size_t kind) const {
        return headerWords + 2 * static_cast<std::uint32_t>(layerKinds[kind].perLayer.size());
    }
};

// The index of each kernel in Manifest::kernels(), and so in the kernels of the package and of a contract.
constexpr std::size_t kDecodeKernel = 0;
constexpr std::size_t kPrefillKernel = 1;
constexpr std::size_t kDecodeAltKernel = 2;  // only when the manifest has pipeline.decode_alt
static_assert(kDecodeKernel == 0 && kPrefillKernel == 1 && kDecodeAltKernel == 2, "kernels() fills the vector densely");

// The model.json of a package (written by the package exporter of the npu_dsl repository), validated. Only what a
// language model with a prefill and a decode kernel and a layer table (one, or one per layer kind) needs; anything else
// is refused by name.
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
    std::uint32_t statusCmx = 0;  // a SHAVE that ran out of CMX reports this; 0: the package does not name it
    std::uint32_t vocab = 0;
    std::uint32_t maxSeq = 0;
    std::uint32_t maxTokens = 0;
    std::uint32_t logitsRows = 0;
    // > 0: the kernels take the embeddings of the tokens (io embeds: f16 rows of this many elements, built by the host)
    // instead of token ids; 0: they take ids
    std::uint32_t embedWidth = 0;
    // pipeline: the prefill kernel only fills the caches, no logits (the last token of a step goes through decode), the
    // logits are soft-capped (cap * tanh(x / cap); 0: not)
    bool prefillKvOnly = false;
    float logitSoftcap = 0;
    LayerTable table;
    KernelDesc decode;
    KernelDesc prefill;
    // pipeline.decode_alt: a decode step at a position from `from` on runs this kernel instead of `decode`
    struct DecodeAlt {
        KernelDesc kernel;
        std::uint32_t from = 0;
    };
    std::optional<DecodeAlt> decodeAlt;
    // pipeline.long_rope: a sequence of more than `from` tokens reads the global `table` from the package file `file`
    // (the long RoPE factors) instead of the one in the weights
    struct LongRope {
        std::uint32_t from = 0;
        std::string table;
        std::string file;
    };
    std::optional<LongRope> longRope;
    // Every kernel the plugin launches, at the indices kDecodeKernel, kPrefillKernel and (if any) kDecodeAltKernel. The
    // package and the contracts hold their kernels in this order and are indexed by these constants.
    std::vector<const KernelDesc*> kernels() const {
        std::vector<const KernelDesc*> all(decodeAlt ? kDecodeAltKernel + 1 : kDecodeAltKernel);
        all[kDecodeKernel] = &decode;
        all[kPrefillKernel] = &prefill;
        if (decodeAlt) {
            all[kDecodeAltKernel] = &decodeAlt->kernel;
        }
        return all;
    }
    PackageDesc package;
    std::map<std::string, std::uint64_t> globals;  // name -> bytes, union of both kernels
    std::vector<WeightDesc> weights;               // globals first, then the layers' per-layer weights in table order
};

// Throws (naming the field) when the text is not a manifest this plugin can run.
Manifest parseManifest(const std::string& text);

}  // namespace intel_npu::megakernel
