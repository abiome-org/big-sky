#pragma once

#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <variant>
#include <vector>

namespace sierra::json {

// Preserve the number token so 64-bit seeds never pass through a double.
struct Number {
    std::string token;
};
struct Value {
    using Array = std::vector<Value>;
    using Object = std::map<std::string, Value, std::less<>>;
    std::variant<std::nullptr_t, bool, Number, std::string, Array, Object> data;

    template <class T> const T& as() const {
        if (auto v = std::get_if<T>(&data)) return *v;
        throw std::runtime_error("Unexpected JSON type");
    }
    const Value* find(std::string_view name) const {
        auto& obj = as<Object>();
        auto it = obj.find(name);
        return it == obj.end() ? nullptr : &it->second;
    }
    const Value& at(std::string_view name) const {
        if (auto v = find(name)) return *v;
        throw std::runtime_error("Missing JSON field " + std::string(name));
    }
    template <class T> T number() const {
        auto& s = as<Number>().token;
        T result;
        auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), result);
        if (ec != std::errc{} || end != s.data() + s.size() || !std::isfinite(result))
            throw std::runtime_error("Invalid or out-of-range number " + s);
        return result;
    }
    template <class T> T get(std::string_view name, T fallback) const {
        auto v = find(name);
        if (!v) return fallback;
        if constexpr (std::is_same_v<T, bool> || std::is_same_v<T, std::string>)
            return v->as<T>();
        else
            return v->number<T>();
    }
    std::string get(std::string_view name, const char* fallback) const { return get(name, std::string(fallback)); }
    const Array& items(std::string_view name) const {
        static const Array empty;
        auto v = find(name);
        return v ? v->as<Array>() : empty;
    }
    const Value& object(std::string_view name) const {
        static const Value empty{Object{}};
        auto v = find(name);
        if (v) v->as<Object>();
        return v ? *v : empty;
    }
};

class Parser {
    std::string_view input;
    size_t i = 0;
    [[noreturn]] void error() const { throw std::runtime_error("Invalid JSON at byte " + std::to_string(i)); }
    char peek() const { return i < input.size() ? input[i] : '\0'; }
    bool take(char c) {
        if (peek() != c) return false;
        ++i;
        return true;
    }
    void space() {
        while (take(' ') || take('\n') || take('\t') || take('\r')) {
        }
    }
    unsigned hex4() {
        unsigned n;
        if (input.size() - i < 4) error();
        auto [end, ec] = std::from_chars(input.data() + i, input.data() + i + 4, n, 16);
        i += 4;
        if (ec != std::errc{} || end != input.data() + i) error();
        return n;
    }
    std::string string() {
        if (!take('"')) error();
        std::string s;
        while (!take('"')) {
            if ((unsigned char)peek() < 32) error();
            if (!take('\\')) {
                s += input[i++];
                continue;
            }
            if (take('u')) {
                unsigned cp = hex4();
                if (cp >= 0xd800 && cp <= 0xdbff) {
                    if (!take('\\') || !take('u')) error();
                    unsigned lo = hex4();
                    if (lo < 0xdc00 || lo > 0xdfff) error();
                    cp = 0x10000 + (cp - 0xd800) * 1024 + lo - 0xdc00;
                } else if (cp >= 0xdc00 && cp <= 0xdfff)
                    error();
                if (cp < 128)
                    s += char(cp);
                else {
                    int tails = cp < 0x800 ? 1 : cp < 0x10000 ? 2 : 3;
                    s += char((0xff << (7 - tails)) | (cp >> (6 * tails)));
                    while (tails) s += char(0x80 | ((cp >> (6 * --tails)) & 63));
                }
            } else {
                constexpr std::string_view escapes = "\"\\/bfnrt";
                auto n = escapes.find(peek());
                if (n == escapes.npos) error();
                s += "\"\\/\b\f\n\r\t"[n];
                ++i;
            }
        }
        return s;
    }
    void digits() {
        size_t start = i;
        while (peek() >= '0' && peek() <= '9') ++i;
        if (i == start) error();
    }
    Value value(int depth) {
        if (depth > 128) error();
        space();
        if (take('{')) {
            Value::Object obj;
            space();
            if (!take('}')) {
                do {
                    space();
                    auto key = string();
                    space();
                    if (!take(':') || !obj.emplace(std::move(key), value(depth + 1)).second) error();
                    space();
                } while (take(','));
                if (!take('}')) error();
            }
            return {std::move(obj)};
        }
        if (take('[')) {
            Value::Array a;
            space();
            if (!take(']')) {
                do {
                    a.push_back(value(depth + 1));
                    space();
                } while (take(','));
                if (!take(']')) error();
            }
            return {std::move(a)};
        }
        if (peek() == '"') return {string()};
        if (input.substr(i, 4) == "null") {
            i += 4;
            return {nullptr};
        }
        if (input.substr(i, 4) == "true") {
            i += 4;
            return {true};
        }
        if (input.substr(i, 5) == "false") {
            i += 5;
            return {false};
        }
        size_t start = i;
        take('-');
        if (!take('0')) digits();
        if (take('.')) digits();
        if (take('e') || take('E')) {
            if (!take('+')) take('-');
            digits();
        }
        return {Number{std::string(input.substr(start, i - start))}};
    }

  public:
    explicit Parser(std::string_view text) : input(text) {}
    Value parse() {
        auto v = value(0);
        space();
        if (i != input.size()) error();
        return v;
    }
};

inline Value read(const std::filesystem::path& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot read " + path.string());
    std::string text(std::istreambuf_iterator<char>(f), {});
    try {
        auto v = Parser(text).parse();
        if (v.get("schema_version", 1) != 1) throw std::runtime_error("Unsupported schema version");
        return v;
    } catch (const std::exception& e) {
        throw std::runtime_error(path.string() + ": " + e.what());
    }
}

inline std::string quote(std::string_view s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c < 32) {
            constexpr char hex[] = "0123456789abcdef";
            out += "\\u00";
            out += hex[c >> 4];
            out += hex[c & 15];
        } else {
            if (c == '"' || c == '\\') out += '\\';
            out += c;
        }
    }
    return out + '"';
}

} // namespace sierra::json
