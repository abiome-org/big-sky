#include "world_internal.hpp"

namespace sierra::tile {
namespace {
constexpr PartId infrastructure = 13;

float pin(int i, int count) {
    return (i - (count - 1) * .5f) * .85f;
}

// Sample along the length of the grain so checks are continuous around the UV
// seam. The end rings stay circular where the end grain meets the shaft.
void weather_timber(Mesh& shaft, int sides, int rings) {
    for (int row = 0; row <= rings; ++row) {
        float v = float(row) / rings;
        for (int column = 0; column <= sides; ++column) {
            int i = row * (sides + 1) + column;
            auto& p = shaft.positions[i];
            auto& attr = shaft.attrs[i];
            Vec3 radial = normalize(Vec3{p.x, p.y, 0});
            float grain = gradient_noise(radial * 5 + Vec3{0, 0, p.z * .64f});
            float check = smoothstep(.65f, .94f, value_noise(radial * 8 + Vec3{0, 0, p.z * .85f}));
            float end = smoothstep(0, .04f, std::min(v, 1 - v));
            p += radial * ((.006f * grain - .005f * check) * end);
            attr.height_above_ground = p.z - .45f;
            attr.moisture = .6f * (1 - smoothstep(0, .75f, attr.height_above_ground));
            attr.color_jitter = clampf(2 * grain - check, -1.f, 1.f);
            attr.ao = 1 - .8f * check;
            attr.drip_factor = check;
        }
    }
    geom_ops::compute_normals(shaft);
    for (int row = 0; row <= rings; ++row) {
        int i = row * (sides + 1);
        auto& n = shaft.normals;
        n[i] = n[i + sides] = normalize(n[i] + n[i + sides]);
    }
    geom_ops::compute_tangents(shaft);
}

void make_pole(AssetGeometry& a, float height, float radius, int count, bool lamp, bool detail, bool timber,
               MaterialId shaft, MaterialId steel, MaterialId ceramic) {
    using namespace geom_ops;
    auto& m = a.meshes.emplace_back();
    float top = height - (count ? .25f : 0);
    auto tube = [&](Vec3 base, float r0, float r1, float length, MaterialId mat, int n = 12) {
        append_mesh(m, make_cylinder(r0, r1, length, n, 1, mat, infrastructure), Mat4::translation(base));
    };
    auto block = [&](Vec3 center, Vec3 half, MaterialId mat, float bevel) {
        auto shape = detail ? make_beveled_box(half, bevel, mat, infrastructure)
                            : make_box(half, mat, infrastructure);
        append_mesh(m, shape, Mat4::translation(center));
    };
    if (detail && timber) {
        constexpr int sides = 40;
        int rings = int(clampf(std::ceil(height / .14f), 2, 192));
        auto trunk = make_cylinder(radius, .085f, top + .45f, sides, rings, shaft, infrastructure);
        weather_timber(trunk, sides, rings);
        append_mesh(m, trunk, Mat4::translation({0, 0, -.45f}));
    } else {
        tube({0, 0, -.45f}, radius, .085f, top + .45f, shaft, detail ? 24 : 10);
    }
    if (count) {
        float reach = pin(count - 1, count) + .16f;
        block({0, 0, top}, {reach, .065f, .069f}, shaft, .007f);
        if (detail) {
            auto bolt = [&](float x, float z, float half) {
                auto through = Mat4::translation({x, -half, z}) * Mat4::rotation_x(-kPi * .5f);
                append_mesh(m, make_cylinder(.01f, .01f, 2 * half, 8, 1, steel, infrastructure), through);
                for (float side : {-1.f, 1.f}) {
                    auto end = Mat4::translation({x, side * (half - .01f), z}) *
                               Mat4::rotation_x(-side * kPi * .5f);
                    append_mesh(m, make_cylinder(.023f, .023f, .018f, 6, 1, steel, infrastructure), end);
                }
            };
            bolt(0, top - .025f, .095f);
            if (count > 1) {
                bolt(0, top - .59f, .102f);
                for (float side : {-1.f, 1.f}) {
                    float x = .72f * reach * side;
                    auto brace = Vec3{x, 0, .59f};
                    auto xf = Mat4::translation(Vec3{0, .08f, top - .59f} + brace * .5f) *
                              Mat4::rotation_y(std::atan2(brace.x, brace.z));
                    append_mesh(m, make_box({.026f, .006f, length(brace) * .5f}, steel, infrastructure), xf);
                    bolt(x, top, .08f);
                }
            }
        }
        for (int i = 0; i < count; ++i) {
            float x = pin(i, count);
            tube({x, 0, top + .067f}, .024f, .024f, .12f, steel);
            tube({x, 0, height - .127f}, .046f, .035f, .128f, ceramic);
            if (detail) {
                for (int j = 0; j < 3; ++j)
                    tube({x, 0, height - .12f + .037f * j}, .077f, .043f, .022f, ceramic, 18);
                tube({x, 0, height - .016f}, .048f, .048f, .012f, steel);
            }
        }
    }
    if (lamp) {
        float z = top - (count ? 2.3f : .32f);
        float r = lerpf(radius, .085f, (z + .45f) / (top + .45f));
        tube({0, 0, z - .08f}, r + .007f, r + .007f, .16f, steel);
        auto& mast = a.curves.emplace_back();
        mast.type = CurveSet::CurveType::RoundBSpline;
        mast.material = steel;
        mast.part = infrastructure;
        mast.add_strand({{0, 0, z}, {.23f, 0, z + .08f}, {.8f, 0, z + .66f}, {1.46f, 0, z + .74f},
                         {2, 0, z + .76f}, {2.1f, 0, z + .76f}},
                        {.052f, .048f, .04f, .036f, .034f, .034f});
        block({2.32f, 0, z + .77f}, {.37f, .165f, .077f}, steel, .045f);
        block({2.42f, 0, z + .686f}, {.21f, .13f, .023f}, ceramic, .016f);
    }
    a.bounds = compute_asset_bounds(a);
}

// A uniformly loaded, shallow span is parabolic. Uniform B-splines reproduce
// a quadratic with a constant 1/3-knot variance. Subtract that bias and extend
// the control polygon one knot at each end to land exactly on both pins.
void wire(CurveSet& c, Vec3 a, Vec3 b, float sag, float radius) {
    constexpr int segments = 4;
    uint32_t base = c.vertices.size();
    for (int i = -1; i <= segments + 1; ++i) {
        float t = float(i) / segments;
        Vec3 p = a + (b - a) * t;
        p.z -= 4 * sag * (t * (1 - t) + 1.f / (3 * segments * segments));
        c.vertices.emplace_back(p, radius);
    }
    for (int i = 0; i < segments; ++i) c.indices.push_back(base + i);
}
} // namespace

void Builder::pole(const Value& v, InstanceMeta& meta) {
    Vec2 xy{v.at("x").number<float>(), v.at("y").number<float>()};
    float height = meta.height_m = positive(v.at("height_m").number<float>(), "height_m");
    int count = v.get("cables", 0);
    if (count < 0 || count > 6) throw std::runtime_error("Invalid pole cable count");
    bool lamp = v.get("street_lamp", false);
    // Physical dimensions must be the same in massing and materials passes.
    auto name = v.get("material", "weathered_timber");
    float radius = name == "weathered_timber" ? .16f : .115f;
    auto key = "pole/" + std::to_string(height) + "/" + name + "/" + std::to_string(count) +
               (lamp ? "/lamp" : "");
    auto& proto = pole_models[key];
    if (!proto) {
        proto = &asset(key);
        make_pole(*proto, height, radius, count, lamp, tile.passes.architectural_detail, name == "weathered_timber",
                  material(name, B::WeatheredTimber),
                  material("galvanized_steel", B::GalvanizedSteel), material("glazed_porcelain", B::LimeMortar));
    }
    auto base = xyz(xy, v.get("ground_z", tile.elevation(xy)));
    auto xf = Mat4::translation(base) * Mat4::rotation_z(deg_to_rad(v.get("arm_azimuth_deg", 0.f)));
    poles[meta.instance_id] = {base + Vec3{0, 0, height}, xf.transform_vector({1, 0, 0}), height, count};
    meta.area_m2 = kPi * radius * radius;
    tile.scene.assets.push_back({proto, Mat4d::from_mat4(xf), {.instance_id = meta.instance_id}});
}

void Builder::power_line(const Value& v, InstanceMeta& meta) {
    const auto& ids = v.items("poles");
    if (ids.size() != 2) throw std::runtime_error("Power line requires two pole IDs");
    auto pole_at = [&](int index) {
        auto it = poles.find(ids[index].number<uint32_t>());
        if (it == poles.end()) throw std::runtime_error("Unknown power line support");
        return it->second;
    };
    Pole a = pole_at(0), b = pole_at(1);
    int count = v.get("cables", std::min(a.cables, b.cables));
    if (count < 1 || count > std::min(a.cables, b.cables))
        throw std::runtime_error("Power line requires matching attachment points");
    Vec3 delta = b.top - a.top;
    Vec3 across{-delta.y, delta.x, 0};
    float span = positive(length(across), "Horizontal span");
    float radius = positive(v.get("cable_radius_m", .008f), "cable_radius_m");
    meta.height_m = std::max(a.height, b.height) + radius;
    meta.area_m2 = 2 * radius * span * count;
    // Default tension / weight per unit length is a 350 m catenary constant.
    float sag = v.get("sag_m", std::min(span * span / (8 * 350), .04f * span));
    if (sag < 0) throw std::runtime_error("Negative power line sag");
    auto& model = asset("power_line");
    auto& c = model.curves.emplace_back();
    c.type = CurveSet::CurveType::RoundBSpline;
    c.part = infrastructure;
    c.material = material("galvanized_steel", B::GalvanizedSteel);
    auto offset = [&](const Pole& p, int i) {
        int first = (p.cables - count) / 2;
        return p.arm * pin(first + (dot(across, p.arm) < 0 ? count - 1 - i : i), p.cables);
    };
    for (int i = 0; i < count; ++i) {
        Vec3 start = offset(a, i), end = delta + offset(b, i);
        wire(c, start, end, sag, radius);
        conductors.push_back({a.top + start, a.top + end, sag});
    }
    model.bounds = geom_ops::compute_asset_bounds(model);
    tile.scene.assets.push_back({&model, Mat4d::translation(Vec3d(a.top)), {.instance_id = meta.instance_id}});
}
} // namespace sierra::tile
