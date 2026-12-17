// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Minimal strict JSON reader for model.json (RFC 8259 subset: no duplicate keys, integers kept exact).
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace intel_npu::megakernel::json {

class value {
public:
    enum class kind { null, boolean, number, string, array, object };

    kind type() const noexcept { return kind_; }
    bool is(kind k) const noexcept { return kind_ == k; }

    const std::string & str() const { expect(kind::string, "string"); return string_; }
    bool boolean() const { expect(kind::boolean, "boolean"); return boolean_; }
    const std::vector<value> & array() const { expect(kind::array, "array"); return array_; }
    const std::map<std::string, value> & object() const { expect(kind::object, "object"); return object_; }

    // Exact unsigned integer; rejects fractions, exponents, negatives and overflow.
    std::uint64_t u64() const {
        expect(kind::number, "unsigned integer");
        if (!integral_ || negative_) { throw std::runtime_error("JSON: expected an unsigned integer, got " + text_); }
        return unsigned_;
    }
    std::uint32_t u32() const {
        const auto n = u64();
        if (n > UINT32_MAX) { throw std::runtime_error("JSON: integer exceeds 32 bits: " + text_); }
        return static_cast<std::uint32_t>(n);
    }

    // the literal text of a number (for decimals, which u64() refuses)
    const std::string & literal() const { expect(kind::number, "number"); return text_; }

    bool has(const std::string & key) const { return object().count(key) != 0; }
    const value & at(const std::string & key) const {
        const auto & o = object();
        const auto it = o.find(key);
        if (it == o.end()) { throw std::runtime_error("JSON: missing key \"" + key + "\""); }
        return it->second;
    }

    static value parse(const std::string & text);

private:
    friend class parser;
    void expect(kind k, const char * what) const {
        if (kind_ != k) { throw std::runtime_error(std::string("JSON: expected ") + what); }
    }
    kind kind_ = kind::null;
    bool boolean_ = false;
    bool integral_ = false;
    bool negative_ = false;
    std::uint64_t unsigned_ = 0;
    std::string text_;    // number literal
    std::string string_;
    std::vector<value> array_;
    std::map<std::string, value> object_;
};

class parser {
public:
    explicit parser(const std::string & text) : s_(text) {}

    value document() {
        value v = parse_value(0);
        skip();
        if (i_ != s_.size()) { fail("trailing characters"); }
        return v;
    }

private:
    static constexpr int max_depth = 64;
    const std::string & s_;
    std::size_t i_ = 0;

    [[noreturn]] void fail(const std::string & what) const {
        throw std::runtime_error("JSON: " + what + " at offset " + std::to_string(i_));
    }
    void skip() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) { ++i_; }
    }
    bool eat(char c) {
        skip();
        if (i_ < s_.size() && s_[i_] == c) { ++i_; return true; }
        return false;
    }
    void need(char c) {
        if (!eat(c)) { fail(std::string("expected '") + c + "'"); }
    }
    bool literal(const char * word) {
        const std::string w(word);
        if (s_.compare(i_, w.size(), w) == 0) { i_ += w.size(); return true; }
        return false;
    }

    value parse_value(int depth) {
        if (depth > max_depth) { fail("nesting too deep"); }
        skip();
        if (i_ >= s_.size()) { fail("unexpected end"); }
        value v;
        const char c = s_[i_];
        if (c == '{') {
            ++i_;
            v.kind_ = value::kind::object;
            if (eat('}')) { return v; }
            do {
                skip();
                if (i_ >= s_.size() || s_[i_] != '"') { fail("expected object key"); }
                std::string key = parse_string();
                need(':');
                value item = parse_value(depth + 1);
                if (!v.object_.emplace(std::move(key), std::move(item)).second) { fail("duplicate object key"); }
            } while (eat(','));
            need('}');
        } else if (c == '[') {
            ++i_;
            v.kind_ = value::kind::array;
            if (eat(']')) { return v; }
            do {
                v.array_.push_back(parse_value(depth + 1));
            } while (eat(','));
            need(']');
        } else if (c == '"') {
            v.kind_ = value::kind::string;
            v.string_ = parse_string();
        } else if (literal("true")) {
            v.kind_ = value::kind::boolean;
            v.boolean_ = true;
        } else if (literal("false")) {
            v.kind_ = value::kind::boolean;
        } else if (literal("null")) {
            v.kind_ = value::kind::null;
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            parse_number(v);
        } else {
            fail("unexpected character");
        }
        return v;
    }

    void parse_number(value & v) {
        const std::size_t start = i_;
        v.kind_ = value::kind::number;
        if (s_[i_] == '-') { v.negative_ = true; ++i_; }
        if (i_ >= s_.size() || s_[i_] < '0' || s_[i_] > '9') { fail("malformed number"); }
        if (s_[i_] == '0' && i_ + 1 < s_.size() && s_[i_ + 1] >= '0' && s_[i_ + 1] <= '9') { fail("leading zero"); }
        bool overflow = false;
        while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') {
            const unsigned d = unsigned(s_[i_] - '0');
            if (v.unsigned_ > (UINT64_MAX - d) / 10) { overflow = true; }
            v.unsigned_ = v.unsigned_ * 10 + d;
            ++i_;
        }
        v.integral_ = !overflow;
        if (i_ < s_.size() && s_[i_] == '.') {
            v.integral_ = false;
            ++i_;
            if (i_ >= s_.size() || s_[i_] < '0' || s_[i_] > '9') { fail("malformed fraction"); }
            while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') { ++i_; }
        }
        if (i_ < s_.size() && (s_[i_] == 'e' || s_[i_] == 'E')) {
            v.integral_ = false;
            ++i_;
            if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-')) { ++i_; }
            if (i_ >= s_.size() || s_[i_] < '0' || s_[i_] > '9') { fail("malformed exponent"); }
            while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') { ++i_; }
        }
        v.text_ = s_.substr(start, i_ - start);
    }

    static void utf8(std::string & out, std::uint32_t cp) {
        if (cp < 0x80) {
            out += char(cp);
        } else if (cp < 0x800) {
            out += char(0xC0 | (cp >> 6));
            out += char(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += char(0xE0 | (cp >> 12));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
        } else {
            out += char(0xF0 | (cp >> 18));
            out += char(0x80 | ((cp >> 12) & 0x3F));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
        }
    }

    std::uint32_t hex4() {
        if (i_ + 4 > s_.size()) { fail("short \\u escape"); }
        std::uint32_t cp = 0;
        for (int k = 0; k < 4; ++k) {
            const char h = s_[i_++];
            cp <<= 4;
            if (h >= '0' && h <= '9') { cp |= unsigned(h - '0'); }
            else if (h >= 'a' && h <= 'f') { cp |= unsigned(h - 'a' + 10); }
            else if (h >= 'A' && h <= 'F') { cp |= unsigned(h - 'A' + 10); }
            else { fail("bad \\u escape"); }
        }
        return cp;
    }

    std::string parse_string() {
        ++i_; // opening quote
        std::string out;
        while (true) {
            if (i_ >= s_.size()) { fail("unterminated string"); }
            const char c = s_[i_++];
            if (c == '"') { return out; }
            if (static_cast<unsigned char>(c) < 0x20) { fail("control character in string"); }
            if (c != '\\') { out += c; continue; }
            if (i_ >= s_.size()) { fail("unterminated escape"); }
            const char e = s_[i_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    std::uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (!literal("\\u")) { fail("unpaired surrogate"); }
                        const std::uint32_t lo = hex4();
                        if (lo < 0xDC00 || lo > 0xDFFF) { fail("unpaired surrogate"); }
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        fail("unpaired surrogate");
                    }
                    utf8(out, cp);
                    break;
                }
                default: fail("bad escape");
            }
        }
    }
};

inline value value::parse(const std::string & text) {
    return parser(text).document();
}

} // namespace intel_npu::megakernel::json
