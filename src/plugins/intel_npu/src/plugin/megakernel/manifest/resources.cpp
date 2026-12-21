// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "megakernel/manifest/parse.hpp"

namespace intel_npu::megakernel::manifest_detail {

namespace {

constexpr std::size_t kMaxResources = 1u << 20;
constexpr std::uint32_t kMaxTableWords = 1u << 24;

void onlyKeys(const value& v, const std::string& field, std::initializer_list<const char*> known) {
    for (const auto& item : v.items()) {
        if (std::none_of(known.begin(), known.end(), [&](const char* k) {
                return item.key() == k;
            })) {
            bad(field + "." + item.key(), "is not supported");
        }
    }
}

std::pair<std::uint32_t, std::uint64_t> wordAnd(const value& v, const std::string& field) {
    if (!v.is_array() || v.size() != 2) {
        bad(field, "an entry is [word, value]");
    }
    return {u32(v[0], field), u64(v[1], field)};
}

ResourceDesc parseResource(const value& r, const std::string& rf, const Manifest& m) {
    ResourceDesc d;
    object(r, rf);
    const auto type = text(key(r, "type", rf), rf + ".type");
    d.bytes = u64(key(r, "bytes", rf), rf + ".bytes");
    if (d.bytes == 0) {
        bad(rf + ".bytes", "must be nonzero");
    }
    if (type == "weight") {
        onlyKeys(r, rf, {"type", "file", "tensor", "bytes"});
        d.type = ResourceType::Weight;
        d.file = text(key(r, "file", rf), rf + ".file");
        d.tensor = text(key(r, "tensor", rf), rf + ".tensor");
    } else if (type == "state") {
        if (r.contains("positions")) {
            bad(rf, "a positional state is not supported");
        }
        onlyKeys(r, rf, {"type", "name", "bytes", "dtype", "rewind", "ring"});
        d.type = ResourceType::State;
        d.name = text(key(r, "name", rf), rf + ".name");
        const auto rewind = text(key(r, "rewind", rf), rf + ".rewind");
        if (rewind == "ring") {
            const auto& ring = key(r, "ring", rf);
            KvRing k;
            k.length = u64(key(ring, "length", rf + ".ring"), rf + ".ring.length");
            k.window = u64(key(ring, "window", rf + ".ring"), rf + ".ring.window");
            if (k.window == 0 || k.window > k.length) {
                bad(rf + ".ring", "window must be 1..length");
            }
            d.ring = k;
        } else if (rewind != "none") {
            bad(rf + ".rewind", "must be none or ring");
        } else if (r.contains("ring")) {
            bad(rf + ".ring", "a state that is no ring has no ring");
        }
    } else if (type == "page_directory") {
        onlyKeys(r, rf, {"type", "name", "pool", "bytes"});
        d.type = ResourceType::PageDirectory;
        d.name = text(key(r, "name", rf), rf + ".name");
        if (text(key(r, "pool", rf), rf + ".pool") != "kv" || !m.pages) {
            bad(rf + ".pool", "is not a pool of the manifest");
        }
        if (d.bytes != std::uint64_t(m.pages->maxPages) * 8) {
            bad(rf + ".bytes", "a page directory is max_pages x 8 bytes");
        }
    } else if (type == "const" && m.version == 3) {
        onlyKeys(r, rf, {"type", "fill_u16", "bytes"});
        d.type = ResourceType::Const;
        const auto fill = u32(key(r, "fill_u16", rf), rf + ".fill_u16");
        if (fill > 0xFFFF || d.bytes % 2 != 0) {
            bad(rf, "a const is 16-bit values: fill_u16 at most 0xFFFF, an even number of bytes");
        }
        d.fill = static_cast<std::uint16_t>(fill);
    } else {
        bad(rf + ".type", "must be weight, state or page_directory (got \"" + type + "\")");
    }
    return d;
}

bool isState(const ResourceDesc& r) {
    return r.type == ResourceType::State || r.type == ResourceType::PageDirectory;
}

TableImage parseTable(const value& t, const std::string& tf, std::vector<bool>& used, const Manifest& m) {
    if (m.version == 3) {
        onlyKeys(object(t, tf), tf, {"words", "init", "relocs"});
    } else {
        onlyKeys(object(t, tf), tf, {"words", "init", "addresses"});
    }
    TableImage image;
    image.words = u32(key(t, "words", tf), tf + ".words");
    if (image.words == 0 || image.words > kMaxTableWords) {
        bad(tf + ".words", "must be 1..2^24");
    }
    std::vector<bool> written(image.words, false);
    const auto claim = [&](std::uint32_t word, const std::string& field) {
        if (word >= image.words || written[word]) {
            bad(field, "word " + std::to_string(word) + " is outside the table or written twice");
        }
        written[word] = true;
    };
    for (const auto& e : array(key(t, "init", tf), tf + ".init")) {
        const auto [word, v] = wordAnd(e, tf + ".init");
        if (v > UINT32_MAX) {
            bad(tf + ".init", "a value exceeds 32 bits");
        }
        claim(word, tf + ".init");
        image.init.emplace_back(word, static_cast<std::uint32_t>(v));
    }
    if (m.version == 3) {
        // [word, "abs" | "state", resource]: a weight's device address, or a state's offset in the session's State
        const std::string rf = tf + ".relocs";
        for (const auto& e : array(key(t, "relocs", tf), rf)) {
            if (!e.is_array() || e.size() != 3) {
                bad(rf, "an entry is [word, \"abs\" | \"state\", resource]");
            }
            const auto word = u32(e[0], rf);
            const auto kind = text(e[1], rf);
            const auto resource = u64(e[2], rf);
            if (resource >= used.size()) {
                bad(rf, "resource " + std::to_string(resource) + " does not exist");
            }
            const auto& r = m.resources[static_cast<std::size_t>(resource)];
            if (kind == "abs" ? r.type != ResourceType::Weight : kind != "state" || !isState(r)) {
                bad(rf, "word " + std::to_string(word) + ": a weight is \"abs\", a state or page directory \"state\"");
            }
            claim(word, rf);
            claim(word + 1, rf);
            used[resource] = true;
            (kind == "abs" ? image.addresses : image.stateRelocs).emplace_back(word, static_cast<std::size_t>(resource));
        }
        return image;
    }
    for (const auto& e : array(key(t, "addresses", tf), tf + ".addresses")) {
        const auto [word, resource] = wordAnd(e, tf + ".addresses");
        if (resource >= used.size()) {
            bad(tf + ".addresses", "resource " + std::to_string(resource) + " does not exist");
        }
        claim(word, tf + ".addresses");
        claim(word + 1, tf + ".addresses");
        used[resource] = true;
        image.addresses.emplace_back(word, static_cast<std::size_t>(resource));
    }
    return image;
}

// [offset, offset + bytes) of each entry is inside `total` and overlaps no other.
void disjoint(std::vector<std::pair<std::uint64_t, std::uint64_t>> spans, std::uint64_t total, const std::string& field) {
    std::sort(spans.begin(), spans.end());
    for (std::size_t i = 0; i < spans.size(); ++i) {
        if (spans[i].second > total - std::min(total, spans[i].first) || spans[i].first > total ||
            (i > 0 && spans[i - 1].first + spans[i - 1].second > spans[i].first)) {
            bad(field, "places overlap or pass the arena's bytes");
        }
    }
}

std::uint32_t dtypeBytes(const std::string& dtype) {
    return dtype == "f16" ? 2 : (dtype == "f32" || dtype == "u32" || dtype == "i32") ? 4 : 0;
}

}  // namespace

void parseResources(Context& ctx) {
    const value& root = ctx.root;
    Manifest& m = ctx.m;
    for (const char* old : {"table", "kinds", "layers", "kv_source"}) {
        if (root.contains(old)) {
            bad(old, "belongs to version 1 (version 2 gives resources and tables)");
        }
    }
    for (const auto& pool : object(key(root, "pools", "pools"), "pools").items()) {
        const std::string pf = "pools." + pool.key();
        if (pool.key() != "kv") {
            bad(pf, "only the pool kv is supported");
        }
        onlyKeys(pool.value(), pf, {"page", "max_pages", "k_bytes", "v_bytes"});
        PagesDesc p;
        p.page = u32(key(pool.value(), "page", pf), pf + ".page");
        p.maxPages = u32(key(pool.value(), "max_pages", pf), pf + ".max_pages");
        p.kBytes = u64(key(pool.value(), "k_bytes", pf), pf + ".k_bytes");
        p.vBytes = u64(key(pool.value(), "v_bytes", pf), pf + ".v_bytes");
        if (p.page == 0 || p.maxPages == 0 || p.kBytes == 0 || p.vBytes == 0) {
            bad(pf, "every field must be nonzero");
        }
        m.pages = p;
    }

    const auto& list = array(key(root, "resources", "resources"), "resources");
    if (list.size() > kMaxResources) {
        bad("resources", "has more than 2^20 entries");
    }
    std::set<std::pair<std::string, std::string>> weights;
    for (std::size_t i = 0; i < list.size(); ++i) {
        const std::string rf = "resources[" + std::to_string(i) + "]";
        m.resources.push_back(parseResource(list[i], rf, m));
        const auto& d = m.resources.back();
        if (d.type == ResourceType::Weight && !weights.emplace(d.file, d.tensor).second) {
            bad(rf, "names the tensor " + d.file + ":" + d.tensor + " twice");
        }
    }
    if (m.pages && std::none_of(m.resources.begin(), m.resources.end(), [](const ResourceDesc& r) {
            return r.type == ResourceType::PageDirectory;
        })) {
        bad("pools.kv", "no page directory uses it");
    }

    std::vector<bool> used(m.resources.size(), false);
    for (const auto& t : object(key(root, "tables", "tables"), "tables").items()) {
        m.tables.emplace(t.key(), parseTable(t.value(), "tables." + t.key(), used, m));
    }
    for (std::size_t i = 0; i < used.size(); ++i) {
        if (!used[i] && m.resources[i].type != ResourceType::Const) {  // a const is bound by a kernel's Args
            bad("resources[" + std::to_string(i) + "]", "no table word points at it");
        }
    }
}

void parseArenas(Context& ctx) {
    const value& root = ctx.root;
    Manifest& m = ctx.m;
    const auto& arenas = object(key(root, "arenas", "arenas"), "arenas");
    onlyKeys(arenas, "arenas", {"state", "io", "scratch"});
    Arenas a;

    // State: every state and page directory at its offset, 8-byte aligned (a table word holds the offset; a page
    // directory is u32 pairs)
    const auto& state = object(key(arenas, "state", "arenas"), "arenas.state");
    onlyKeys(state, "arenas.state", {"bytes", "place"});
    a.stateBytes = u64(key(state, "bytes", "arenas.state"), "arenas.state.bytes");
    a.statePlace.assign(m.resources.size(), Arenas::kNoPlace);
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;
    for (const auto& e : array(key(state, "place", "arenas.state"), "arenas.state.place")) {
        const auto [resource, offset] = wordAnd(e, "arenas.state.place");
        if (resource >= m.resources.size() || !isState(m.resources[resource]) ||
            a.statePlace[resource] != Arenas::kNoPlace) {
            bad("arenas.state.place", "resource " + std::to_string(resource) + " is no state or is placed twice");
        }
        if (offset % 8 != 0) {
            bad("arenas.state.place", "resource " + std::to_string(resource) + ": offset is not 8-byte aligned");
        }
        a.statePlace[resource] = offset;
        spans.emplace_back(offset, m.resources[resource].bytes);
    }
    for (std::size_t i = 0; i < m.resources.size(); ++i) {
        if (isState(m.resources[i]) && a.statePlace[i] == Arenas::kNoPlace) {
            bad("arenas.state.place", "places no offset for resources[" + std::to_string(i) + "]");
        }
    }
    disjoint(spans, a.stateBytes, "arenas.state.place");

    // Io: named regions; the status area last, so that no region follows a SHAVE's record
    const auto& io = object(key(arenas, "io", "arenas"), "arenas.io");
    onlyKeys(io, "arenas.io", {"bytes", "regions", "pointers"});
    a.ioBytes = u64(key(io, "bytes", "arenas.io"), "arenas.io.bytes");
    spans.clear();
    for (const auto& r : object(key(io, "regions", "arenas.io"), "arenas.io.regions").items()) {
        const std::string rf = "arenas.io.regions." + r.key();
        static const std::set<std::string> known{"step", "inputs", "logits", "token_out", "status", "pointers"};
        if (known.count(r.key()) == 0) {
            bad(rf, "is not supported (step, inputs, logits, token_out, status, pointers are)");
        }
        onlyKeys(r.value(), rf, {"offset", "bytes", "dtype", "fields"});
        IoRegion region;
        region.offset = u64(key(r.value(), "offset", rf), rf + ".offset");
        region.bytes = u64(key(r.value(), "bytes", rf), rf + ".bytes");
        if (region.offset % 8 != 0 || region.bytes == 0) {
            bad(rf, "offset must be 8-byte aligned and bytes nonzero");
        }
        const std::string dtype = r.value().contains("dtype") ? text(r.value().at("dtype"), rf + ".dtype") : "";
        if (r.key() == "logits" && (dtype != "f32" || region.bytes != std::uint64_t(m.logitsRows) * 4)) {
            bad(rf, "logits must be limits.logits_rows (default vocab) x f32: the kernel writes the final logits");
        }
        if (r.key() == "token_out" && dtype != "u32") {
            bad(rf, "token_out must be u32");
        }
        if (r.key() == "step") {
            for (const auto& f : object(key(r.value(), "fields", rf), rf + ".fields").items()) {
                static const std::set<std::string> fields{"position", "n_tokens", "want_logits"};
                const auto at = u64(f.value(), rf + ".fields." + f.key());
                if (fields.count(f.key()) == 0 || at % 4 != 0 || at + 4 > region.bytes) {
                    bad(rf + ".fields." + f.key(), "is no u32 field of the step (position, n_tokens, want_logits) inside the region");
                }
                a.step[f.key()] = region.offset + at;
            }
        } else if (r.value().contains("fields")) {
            bad(rf + ".fields", "only the region step has fields");
        }
        a.io[r.key()] = region;
        spans.emplace_back(region.offset, region.bytes);
    }
    disjoint(spans, a.ioBytes, "arenas.io.regions");
    for (const char* required : {"logits", "status", "step"}) {
        if (a.io.count(required) == 0) {
            bad("arenas.io.regions", std::string("needs the region ") + required);
        }
    }
    const auto& status = a.io.at("status");
    if (status.bytes != std::uint64_t(m.workers) * (std::uint64_t(m.statusSlotBytes) + m.statusProfileBytes +
                                                    m.statusTraceBytes)) {
        bad("arenas.io.regions.status", "must be workers x (slot_bytes + profile_bytes + trace_bytes)");
    }
    for (const auto& region : a.io) {
        if (region.first != "status" && region.second.offset > status.offset) {
            bad("arenas.io.regions.status", "must be the last region");
        }
    }
    std::set<std::uint64_t> pointerSlots;
    if (io.contains("pointers")) {
        const auto region = a.io.find("pointers");
        for (const auto& p : array(io.at("pointers"), "arenas.io.pointers")) {
            onlyKeys(p, "arenas.io.pointers", {"global", "offset", "bytes"});
            Arenas::PointerSlot slot;
            slot.global = text(key(p, "global", "arenas.io.pointers"), "arenas.io.pointers.global");
            slot.slot = u64(key(p, "offset", "arenas.io.pointers"), "arenas.io.pointers.offset");
            const auto bytes = u64(key(p, "bytes", "arenas.io.pointers"), "arenas.io.pointers.bytes");
            if (region == a.io.end() || slot.slot % 8 != 0 || slot.slot < region->second.offset ||
                slot.slot + 8 > region->second.offset + region->second.bytes || !pointerSlots.insert(slot.slot).second) {
                bad("arenas.io.pointers", "the slot of " + slot.global + " is no free u64 of the region pointers");
            }
            const auto g = m.globals.emplace(slot.global, bytes);
            if (bytes == 0 || (!g.second && g.first->second != bytes)) {
                bad("arenas.io.pointers", "the global " + slot.global + " has no size or two");
            }
            a.pointers.push_back(std::move(slot));
        }
    }

    const auto& scratch = object(key(arenas, "scratch", "arenas"), "arenas.scratch");
    onlyKeys(scratch, "arenas.scratch", {"bytes"});
    a.scratchBytes = u64(key(scratch, "bytes", "arenas.scratch"), "arenas.scratch.bytes");

    // The model inputs, in the order of their slots in the region inputs.
    const auto& inputs = array(key(root, "inputs", "inputs"), "inputs");
    const auto slots = a.io.find("inputs");
    if (inputs.size() == 0 || slots == a.io.end() || slots->second.bytes != 8 * inputs.size()) {
        bad("inputs", "the kernels take at least one model input, and the region inputs is 8 bytes per input");
    }
    std::set<std::string> ports;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const std::string inf = "inputs[" + std::to_string(i) + "]";
        onlyKeys(inputs[i], inf, {"port", "dtype", "row_bytes"});
        ModelInput in;
        in.port = text(key(inputs[i], "port", inf), inf + ".port");
        in.bind = std::string("input:") + in.port;
        in.dtype = text(key(inputs[i], "dtype", inf), inf + ".dtype");
        in.rowBytes = u32(key(inputs[i], "row_bytes", inf), inf + ".row_bytes");
        if (in.port.empty() || !ports.insert(in.port).second) {
            bad(inf + ".port", "is empty or named twice");
        }
        if (dtypeBytes(in.dtype) == 0 || in.rowBytes == 0 || in.rowBytes % dtypeBytes(in.dtype) != 0) {
            bad(inf, "a row is f16, f32, i32 or u32 values: dtype and a whole number of elements");
        }
        if (in.port == kIdsPort && (in.dtype != "u32" || in.rowBytes != 4)) {
            bad(inf, "input_ids must be one u32 per token");
        }
        in.width = in.rowBytes / dtypeBytes(in.dtype);
        a.inputs.push_back({in.port, in.rowBytes, slots->second.offset + 8 * i});
        if (in.port == kIdsPort) {
            m.hasIds = true;
        } else {
            m.inputs.push_back(std::move(in));
        }
    }
    m.arenas = std::move(a);
}

}  // namespace intel_npu::megakernel::manifest_detail
