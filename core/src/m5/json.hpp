// json.hpp - a small JSON reader for safetensors headers and params.json.
#pragma once
#include <cctype>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace m5 {

struct Json {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Json> arr;
    std::map<std::string, Json> obj;

    const Json& at(const std::string& k) const {
        auto it = obj.find(k);
        if (kind != Obj || it == obj.end()) throw std::runtime_error("json: no key " + k);
        return it->second;
    }
    const Json* find(const std::string& k) const {
        auto it = obj.find(k);
        return kind == Obj && it != obj.end() ? &it->second : nullptr;
    }
    int64_t i64() const {
        if (kind != Num) throw std::runtime_error("json: not a number");
        return static_cast<int64_t>(num);
    }

    static Json parse(const char* p, const char* end) {
        Json j;
        p = value(p, end, j);
        p = ws(p, end);
        if (p != end) throw std::runtime_error("json: trailing bytes");
        return j;
    }

private:
    static const char* ws(const char* p, const char* e) {
        while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
        return p;
    }
    static const char* expect(const char* p, const char* e, char c) {
        p = ws(p, e);
        if (p >= e || *p != c) throw std::runtime_error(std::string("json: expected ") + c);
        return p + 1;
    }
    static const char* string(const char* p, const char* e, std::string& out) {
        p = expect(p, e, '"');
        while (p < e && *p != '"') {
            if (*p != '\\') {
                out += *p++;
                continue;
            }
            if (++p >= e) break;
            char c = *p++;
            if (c == 'u') {
                if (e - p < 4) break;
                unsigned cp = std::stoul(std::string(p, 4), nullptr, 16);
                p += 4;
                if (cp < 0x80) {
                    out += static_cast<char>(cp);
                } else if (cp < 0x800) {
                    out += static_cast<char>(0xC0 | (cp >> 6));
                    out += static_cast<char>(0x80 | (cp & 0x3F));
                } else {
                    out += static_cast<char>(0xE0 | (cp >> 12));
                    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                    out += static_cast<char>(0x80 | (cp & 0x3F));
                }
                continue;
            }
            const char* esc = "\"\\/bfnrt";
            const char* rep = "\"\\/\b\f\n\r\t";
            const char* f = std::char_traits<char>::find(esc, 8, c);
            if (!f) throw std::runtime_error("json: bad escape");
            out += rep[f - esc];
        }
        if (p >= e) throw std::runtime_error("json: open string");
        return p + 1;
    }
    static const char* value(const char* p, const char* e, Json& j) {
        p = ws(p, e);
        if (p >= e) throw std::runtime_error("json: unexpected end");
        if (*p == '{') {
            j.kind = Obj;
            p = ws(p + 1, e);
            if (p < e && *p == '}') return p + 1;
            for (;;) {
                std::string k;
                p = string(p, e, k);
                p = expect(p, e, ':');
                p = value(p, e, j.obj[k]);
                p = ws(p, e);
                if (p < e && *p == ',') {
                    ++p;
                    continue;
                }
                return expect(p, e, '}');
            }
        }
        if (*p == '[') {
            j.kind = Arr;
            p = ws(p + 1, e);
            if (p < e && *p == ']') return p + 1;
            for (;;) {
                j.arr.emplace_back();
                p = value(p, e, j.arr.back());
                p = ws(p, e);
                if (p < e && *p == ',') {
                    ++p;
                    continue;
                }
                return expect(p, e, ']');
            }
        }
        if (*p == '"') {
            j.kind = Str;
            return string(p, e, j.str);
        }
        if (e - p >= 4 && std::string(p, 4) == "true") return j.kind = Bool, j.b = true, p + 4;
        if (e - p >= 5 && std::string(p, 5) == "false") return j.kind = Bool, p + 5;
        if (e - p >= 4 && std::string(p, 4) == "null") return p + 4;
        const char* s = p;
        while (p < e && (std::isdigit(static_cast<unsigned char>(*p)) || *p == '-' || *p == '+' || *p == '.' ||
                         *p == 'e' || *p == 'E'))
            ++p;
        if (p == s) throw std::runtime_error("json: bad value");
        j.kind = Num;
        j.num = std::stod(std::string(s, p));
        return p;
    }
};

}  // namespace m5
