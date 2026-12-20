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
    Table,    // a table of Manifest::tables: words the host writes once, the addresses of resources among them
    Global,   // a weight of the package that no layer owns
    Scratch,  // memory the sessions share and no launch keeps
    Io,       // a buffer of the session that the host reads or writes (tokens, logits)
    Const     // a buffer of one 16-bit value in every element (fill)
};

struct ConfigField {
    std::string name;
    std::string bind;  // "" | position | token | n_tokens | want_logits
    std::uint32_t offset = 0;
    bool hasValue = false;  // a constant of the build, written when the kernel is bound
    std::uint32_t value = 0;
};

struct ParamDesc {
    std::string name;
    std::string bind;  // io only: logits | token_out | input:<port of the model>
    std::string dtype;
    ParamRole role = ParamRole::Scratch;
    std::uint64_t bytes = 0;
    std::uint16_t fill = 0;  // const only
};

// An input port of the model whose rows the host copies to a buffer of the kernels (io bind "input:<port>"): one row of
// `width` elements per token, in the buffer's dtype.
struct ModelInput {
    std::string port;
    std::string bind;
    std::string dtype;  // f16 | f32 | i32 | u32
    std::uint32_t width = 0;
    std::uint32_t rowBytes = 0;
};

// The token ids are the model input input_ids: the prefill kernel has them as the io input:input_ids (u32, the most ids one
// launch takes), the decode kernel gets its one id as the config word `token`.
constexpr const char* kIdsPort = "input_ids";
constexpr const char* kIdsBind = "input:input_ids";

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

// The pages of a paged KV cache: a page directory has 2 u32 per page; a page is kBytes of K then vBytes of V
// (contiguous).
struct PagesDesc {
    std::uint32_t page = 0;  // positions per page
    std::uint32_t maxPages = 0;
    std::uint64_t kBytes = 0;
    std::uint64_t vBytes = 0;
};

// A state ring: the sliding window of a cache that keeps `length` positions and reads the last `window` of them.
struct KvRing {
    std::uint64_t length = 0;
    std::uint64_t window = 0;
};

// What a table word can point at.
enum class ResourceType {
    Weight,        // a tensor of a weight file of the package
    State,         // memory of a session, zero at the start of a conversation
    PageDirectory  // the page directory of a paged KV cache, written by the session as it adds pages
};

struct ResourceDesc {
    ResourceType type = ResourceType::State;
    std::string name;  // state, page directory: what errors call it
    std::string file;  // weight: its file and tensor in the package index
    std::string tensor;
    std::size_t weight = 0;  // weight: its index in Manifest::weights
    std::uint64_t bytes = 0;
    std::optional<KvRing> ring;  // state: a ring holds what a rewind needs while the window has not moved past it
};

// A table parameter's words: zero, then `init` (word, value), then at each `addresses` word the 64-bit device address
// of a resource (low word first).
struct TableImage {
    std::uint32_t words = 0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> init;
    std::vector<std::pair<std::uint32_t, std::size_t>> addresses;
};

// A weight the package provides: a global (layer < 0) or a tensor of a layer file.
struct WeightDesc {
    std::string name;
    int layer = -1;  // the index of its file in PackageDesc::layers
    std::uint64_t bytes = 0;
};

struct PackageDesc {
    std::string index;
    std::string globals;
    std::uint64_t alignment = 0;
    std::vector<std::string> layers;  // the weight files other than the globals
};

// The index of each kernel in Manifest::kernels(), and so in the kernels of the package and of a contract.
constexpr std::size_t kDecodeKernel = 0;
constexpr std::size_t kPrefillKernel = 1;
constexpr std::size_t kDecodeAltKernel = 2;  // only when the manifest has pipeline.decode_alt
static_assert(kDecodeKernel == 0 && kPrefillKernel == 1 && kDecodeAltKernel == 2, "kernels() fills the vector densely");

// The model.json of a package (version 2, written by the package exporter of the npu_dsl repository), validated. Only
// what a language model with a prefill and a decode kernel needs; anything else is refused by name. The tables the
// kernels find the weights and the state through are given word for word: the plugin knows no layer or kind.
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
    // The tokens the model has (limits.model_vocab, default vocab): a padded head writes `vocab` rows, the ones past it are
    // no tokens.
    std::uint32_t modelVocab = 0;
    // true: the kernels take the token ids (io input:input_ids of prefill, config word token of decode); false: they take
    // the tokens as other model inputs only (the embeddings of the tokens, for one)
    bool hasIds = false;
    // The model inputs the kernels take per token beside the ids (io "input:<port>" of both kernels), in the manifest's order.
    std::vector<ModelInput> inputs;
    // pipeline: the prefill kernel only fills the caches, no logits (the last token of a step goes through decode)
    bool prefillKvOnly = false;
    std::vector<ResourceDesc> resources;
    std::optional<PagesDesc> pages;  // the pool of the page directories, when there are any
    std::map<std::string, TableImage> tables;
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
    std::vector<WeightDesc> weights;               // globals first, then the weight resources in their order
};

// Throws (naming the field) when the text is not a manifest this plugin can run.
Manifest parseManifest(const std::string& text);

}  // namespace intel_npu::megakernel
