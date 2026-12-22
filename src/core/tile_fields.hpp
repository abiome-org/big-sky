#pragma once

#include "json.hpp"
#include "sierra/math.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <string_view>

namespace sierra::tile {

[[noreturn]] inline void invalid(const std::string& field, const std::string& problem) {
    throw std::runtime_error(field + " " + problem);
}

// `names` holds the spelling of each enumerator, in order.
template <class E, size_t N>
E parse_name(const std::string& text, const std::array<std::string_view, N>& names, const std::string& field) {
    for (size_t i = 0; i < N; ++i)
        if (text == names[i]) return E(i);
    std::string known;
    for (auto name : names) known += (known.empty() ? "" : ", ") + std::string(name);
    invalid(field, "must be one of " + known + ", not \"" + text + "\"");
}

// Strict view of one object in tile.json. A field that is missing, unknown, of the wrong type or out of range throws a
// std::runtime_error that starts with its full path, such as "hydro.bodies[0].kind". A null counts as absent.
class Fields {
    const json::Value* object;
    std::string path;

    template <class Read> auto read(std::string_view key, Read f) const {
        try {
            return f(at(key));
        } catch (const std::runtime_error& e) {
            auto name = field(key);
            if (std::string_view(e.what()).starts_with(name)) throw;
            invalid(name, std::string("is invalid: ") + e.what());
        }
    }

  public:
    static constexpr double kMax = std::numeric_limits<float>::max();

    // An empty `known` accepts every key.
    Fields(const json::Value& value, std::string where, std::initializer_list<std::string_view> known = {})
        : object(&value), path(std::move(where)) {
        auto entries = std::get_if<json::Value::Object>(&value.data);
        if (!entries) invalid(path, "must be an object");
        if (!known.size()) return;
        for (auto& [key, _] : *entries)
            if (std::find(known.begin(), known.end(), key) == known.end()) invalid(field(key), "is not a known field");
    }

    const std::string& where() const { return path; }
    std::string field(std::string_view key) const { return path.empty() ? std::string(key) : path + "." + std::string(key); }
    const json::Value& value() const { return *object; }
    bool has(std::string_view key) const {
        auto v = object->find(key);
        return v && !std::holds_alternative<std::nullptr_t>(v->data);
    }
    const json::Value& at(std::string_view key) const {
        if (!has(key)) invalid(field(key), "is missing");
        return *object->find(key);
    }
    Fields child(std::string_view key, std::initializer_list<std::string_view> known = {}) const {
        return {at(key), field(key), known};
    }
    // An absent array is empty.
    std::vector<Fields> list(std::string_view key, std::initializer_list<std::string_view> known = {}) const {
        std::vector<Fields> out;
        if (!has(key)) return out;
        auto& items = read(key, [](auto& v) { return std::ref(v.template as<json::Value::Array>()); }).get();
        for (size_t i = 0; i < items.size(); ++i)
            out.push_back({items[i], field(key) + "[" + std::to_string(i) + "]", known});
        return out;
    }

    // Inclusive bounds.
    template <class T = float> T number(std::string_view key, double lo = -kMax, double hi = kMax) const {
        T x = read(key, [](auto& v) { return v.template number<T>(); });
        if (double(x) < lo || double(x) > hi) invalid(field(key), "must lie " + range(lo, hi));
        return x;
    }
    template <class T = float> T number_or(std::string_view key, T fallback, double lo = -kMax, double hi = kMax) const {
        return has(key) ? number<T>(key, lo, hi) : fallback;
    }
    float positive(std::string_view key) const {
        float x = number(key);
        if (!(x > 0)) invalid(field(key), "must be positive");
        return x;
    }
    float positive_or(std::string_view key, float fallback) const { return has(key) ? positive(key) : fallback; }
    uint32_t instance_id() const { return number<uint32_t>("instance_id", 1); }
    bool flag(std::string_view key, bool fallback) const {
        return has(key) ? read(key, [](auto& v) { return v.template as<bool>(); }) : fallback;
    }
    std::string text(std::string_view key) const {
        return read(key, [](auto& v) { return v.template as<std::string>(); });
    }
    // A lowercase identifier, such as the name of a plugin, a material or an item.
    std::string name(std::string_view key) const {
        auto s = text(key);
        if (s.empty() || s.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") != s.npos)
            invalid(field(key), "must be a lowercase name, not \"" + s + "\"");
        return s;
    }
    template <class E, size_t N> E choice(std::string_view key, const std::array<std::string_view, N>& names) const {
        return parse_name<E>(text(key), names, field(key));
    }
    template <class E, size_t N>
    E choice_or(std::string_view key, const std::array<std::string_view, N>& names, E fallback) const {
        return has(key) ? choice<E>(key, names) : fallback;
    }
    template <class E, size_t N>
    std::vector<E> choices(std::string_view key, const std::array<std::string_view, N>& names) const {
        if (!has(key)) return {};
        return read(key, [&](auto& v) {
            std::vector<E> out;
            for (auto& item : v.template as<json::Value::Array>())
                out.push_back(parse_name<E>(item.template as<std::string>(), names, field(key)));
            return out;
        });
    }
    template <size_t N> std::array<float, N> vector(std::string_view key, double lo = -kMax, double hi = kMax) const {
        return read(key, [&](auto& v) {
            auto& items = v.template as<json::Value::Array>();
            if (items.size() != N) invalid(field(key), "must hold " + std::to_string(N) + " numbers");
            std::array<float, N> out;
            for (size_t i = 0; i < N; ++i) {
                out[i] = items[i].template number<float>();
                if (double(out[i]) < lo || double(out[i]) > hi) invalid(field(key), "must lie " + range(lo, hi));
            }
            return out;
        });
    }
    // [[x, y], ...] with at least `least` distinct consecutive points.
    std::vector<Vec2> points(std::string_view key, size_t least) const {
        return read(key, [&](auto& v) {
            std::vector<Vec2> line;
            for (auto& item : v.template as<json::Value::Array>()) {
                auto& pair = item.template as<json::Value::Array>();
                if (pair.size() != 2) invalid(field(key), "must hold [x, y] points");
                Vec2 p{pair[0].template number<float>(), pair[1].template number<float>()};
                if (line.empty() || length(p - line.back()) > 1e-4f) line.push_back(p);
            }
            if (line.size() < least) invalid(field(key), "needs at least " + std::to_string(least) + " distinct points");
            return line;
        });
    }
    // Distinct nonzero instance IDs.
    std::vector<uint32_t> ids(std::string_view key) const {
        return read(key, [&](auto& v) {
            std::vector<uint32_t> out;
            for (auto& item : v.template as<json::Value::Array>()) {
                auto id = item.template number<uint32_t>();
                if (!id || std::find(out.begin(), out.end(), id) != out.end())
                    invalid(field(key), "must hold distinct nonzero instance IDs");
                out.push_back(id);
            }
            return out;
        });
    }
    // The size of a raster with its samples on the corners of the area it covers.
    std::pair<int, int> grid() const {
        int rows = number<int>("rows", 2), cols = number<int>("cols", 2);
        if (size_t(rows) * cols > INT32_MAX / 2) invalid(field("rows"), "and cols describe too large a grid");
        return {rows, cols};
    }

  private:
    static std::string range(double lo, double hi) {
        auto text = [](double x) {
            char s[32];
            return std::string(s, std::to_chars(s, s + sizeof s, x).ptr);
        };
        if (hi >= kMax) return "at or above " + text(lo);
        return "between " + text(lo) + " and " + text(hi);
    }
};

} // namespace sierra::tile
