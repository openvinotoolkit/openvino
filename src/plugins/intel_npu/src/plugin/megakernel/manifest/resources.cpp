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
    } else {
        bad(rf + ".type", "must be weight, state or page_directory (got \"" + type + "\")");
    }
    return d;
}

TableImage parseTable(const value& t, const std::string& tf, std::vector<bool>& used) {
    onlyKeys(object(t, tf), tf, {"words", "init", "addresses"});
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
        m.tables.emplace(t.key(), parseTable(t.value(), "tables." + t.key(), used));
    }
    for (std::size_t i = 0; i < used.size(); ++i) {
        if (!used[i]) {
            bad("resources[" + std::to_string(i) + "]", "no table word points at it");
        }
    }
}

}  // namespace intel_npu::megakernel::manifest_detail
