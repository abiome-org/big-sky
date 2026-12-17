#pragma once

#include "sierra/world.hpp"
#include "sierra/geom_ops.hpp"
#include "json.hpp"

namespace sierra::tile {
using B = BuiltinMaterial;
using json::Value;
using Polygon = std::vector<Vec2>;

inline Vec3 xyz(Vec2 p, float z = 0) {
    return {p.x, p.y, z};
}
inline Vec2 left(Vec2 p) {
    return {-p.y, p.x};
}
inline Vec2 unit(Vec2 p) {
    return p / std::max(1e-7f, length(p));
}
inline float cross2(Vec2 a, Vec2 b) {
    return a.x * b.y - a.y * b.x;
}
inline float positive(float x, const char* field) {
    if (!(x > 0)) throw std::runtime_error(std::string(field) + " must be positive");
    return x;
}

inline Vec3 tint(const Value& v, const char* key, Vec3 fallback = Vec3(1)) {
    if (!v.find(key)) return fallback;
    auto& a = v.items(key);
    if (a.size() != 3) throw std::runtime_error(std::string(key) + " requires RGB multipliers");
    Vec3 scale{a[0].number<float>(), a[1].number<float>(), a[2].number<float>()};
    if (scale.x < 0 || scale.y < 0 || scale.z < 0)
        throw std::runtime_error(std::string(key) + " must be nonnegative");
    return scale;
}

inline Polygon points(const Value::Array& data, std::string_view key) {
    Polygon p;
    for (auto& point : data) {
        auto& pair = point.as<Value::Array>();
        if (pair.size() != 2) throw std::runtime_error("Expected [x, y] point");
        Vec2 v{pair[0].number<float>(), pair[1].number<float>()};
        if (p.empty() || length(v - p.back()) > 1e-4f) p.push_back(v);
    }
    if (p.size() < 2) throw std::runtime_error("Too few points for " + std::string(key));
    return p;
}

inline Polygon points(const Value& object, std::string_view key) {
    return points(object.at(key).as<Value::Array>(), key);
}

// Clip a convex polygon to the nonnegative side of a line.
template <class Distance> Polygon clip(const Polygon& p, Distance distance) {
    Polygon result;
    if (p.empty()) return result;
    auto a = p.back();
    float da = distance(a);
    for (auto b : p) {
        float db = distance(b);
        if ((da < 0) != (db < 0)) result.push_back(a + (b - a) * (da / (da - db)));
        if (db >= 0) result.push_back(b);
        a = b;
        da = db;
    }
    return result;
}

inline void triangle(Mesh& m, Vec3 a, Vec3 b, Vec3 c, MaterialId material, PartId part) {
    if (length_sq(cross(b - a, c - a)) < 1e-14f) return;
    uint32_t i = m.positions.size();
    m.positions.insert(m.positions.end(), {a, b, c});
    m.indices.insert(m.indices.end(), {i, i + 1, i + 2});
    m.face_materials.push_back(material);
    m.face_parts.push_back(part);
}
inline void quad(Mesh& m, Vec3 a, Vec3 b, Vec3 c, Vec3 d, MaterialId material, PartId part) {
    triangle(m, a, b, c, material, part);
    triangle(m, a, c, d, material, part);
}

struct Builder {
    struct Pole {
        Vec3 top, arm;
        float height;
        int cables;
    };
    struct PlantMaterials {
        MaterialId wood{}, leaf{}, dry{}, core{};
    };
    struct Crown {
        AssetGeometry* asset = nullptr;
        float radius = 0;
        PlantMaterials materials;
    };
    struct Conductor {
        Vec3 a, b;
        float sag;
        Vec3 displacement(Vec3 p) const {
            Vec2 axis{b.x - a.x, b.y - a.y};
            float t = saturate(dot(Vec2{p.x - a.x, p.y - a.y}, axis) / std::max(1e-6f, dot(axis, axis)));
            Vec3 q = lerp(a, b, t);
            q.z -= 4 * sag * t * (1 - t);
            return q - p;
        }
    };
    CompiledTile& tile;
    const KnowledgeLibrary& knowledge;
    std::unordered_map<std::string, MaterialId> materials;
    std::unordered_map<std::string, AssetGeometry*> pole_models;
    std::map<std::pair<std::string, int>, AssetGeometry*> props;
    std::unordered_map<std::string, Crown> crowns;
    std::unordered_map<uint32_t, Pole> poles;
    std::vector<Conductor> conductors;
    std::unordered_map<std::string, size_t> furniture;
    std::vector<float> paving;
    float cell = .5f;
    int rows = 0, cols = 0;

    MaterialId material(const std::string& name, B fallback) const {
        if (!tile.passes.materials) return mat_id(B::DefaultNeutral);
        auto it = materials.find(name);
        return it == materials.end() ? mat_id(fallback) : it->second;
    }
    MaterialId tinted(MaterialId id, const Value& v, const char* key, uint32_t instance,
                      Vec3 fallback = Vec3(1), float nir_scale = 1) const;
    AssetGeometry& asset(const std::string& name) {
        auto& a = *tile.prototypes.emplace_back(std::make_unique<AssetGeometry>());
        a.asset_name = name;
        return a;
    }
    void building(const Value& b, InstanceMeta& meta);
    void plant(const Value& v, InstanceMeta& meta);
    void pole(const Value& v, InstanceMeta& meta);
    void power_line(const Value& v, InstanceMeta& meta);
};
} // namespace sierra::tile
