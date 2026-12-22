#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <initializer_list>
#include <span>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

Mat4 move(float x, float y, float z) {
    return Mat4::translation({x, y, z});
}
// Local +X runs from a to b and local +Z stays as close to up as possible.
Mat4 along(Vec3 a, Vec3 b, Vec3 up = Z) {
    Vec3 u = normalize(b - a);
    if (std::abs(dot(u, normalize(up))) > .999f) up = std::abs(u.x) < .9f ? X : Y;
    Vec3 v = normalize(cross(up, u));
    return Mat4::from_basis(u, v, cross(u, v), a);
}

// Fabrication frame. Geometry is authored in local metres and merged into
// one mesh per semantic part.
struct Weld {
    Mesh* mesh;
    PartId part;
    Mat4 frame{};

    Weld at(const Mat4& xf) const { return {mesh, part, frame * xf}; }
    Weld at(Vec3 p) const { return at(Mat4::translation(p)); }
    void add(const Mesh& m, const Mat4& xf = {}, float tint = 0) const {
        geom_ops::append_mesh(*mesh, m, frame * xf, tint);
    }
    void box(Vec3 center, Vec3 size, MaterialId mat, float bevel = 0, float tint = 0) const {
        add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), Mat4::translation(center), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, MaterialId mat, int sides = 10) const { cone(a, b, r, r, mat, sides); }
    void cone(Vec3 a, Vec3 b, float r0, float r1, MaterialId mat, int sides = 10) const {
        auto f = Basis::from_normal(b - a);
        add(geom_ops::make_cylinder(r0, r1, length(b - a), sides, 1, mat, part),
            Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }
    // Flat stock from a to b. Depth h lies in the plane that contains up.
    void bar(Vec3 a, Vec3 b, float w, float h, MaterialId mat, Vec3 up = Z) const {
        at(along(a, b, up)).box({length(b - a) * .5f, 0, 0}, {length(b - a), w, h}, mat);
    }
    void wide_flange(Vec3 a, Vec3 b, float h, float w, MaterialId mat, Vec3 up = Z) const {
        auto s = at(along(a, b, up));
        float l = length(b - a), tf = .055f * h + .003f, tw = .032f * h + .003f;
        s.box({l * .5f, 0, 0}, {l, tw, h - 2 * tf}, mat);
        for (float e : {-1.f, 1.f}) s.box({l * .5f, 0, e * (h - tf) * .5f}, {l, w, tf}, mat);
    }
    // Toes point along local +Y when lean is positive.
    void channel(Vec3 a, Vec3 b, float h, float w, float lean, MaterialId mat, Vec3 up = Z) const {
        auto s = at(along(a, b, up));
        float l = length(b - a), t = .045f * h + .003f;
        s.box({l * .5f, 0, 0}, {l, t, h}, mat);
        for (float e : {-1.f, 1.f}) s.box({l * .5f, lean * w * .5f, e * (h - t) * .5f}, {l, w, t}, mat);
    }
    void angle(Vec3 a, Vec3 b, float leg, MaterialId mat, Vec3 up = Z) const {
        auto s = at(along(a, b, up));
        float l = length(b - a), t = .1f * leg;
        s.box({l * .5f, 0, -leg * .5f}, {l, t, leg}, mat);
        s.box({l * .5f, leg * .5f, 0}, {l, leg, t}, mat);
    }
    // Convex outline in local XY, counterclockwise, centred on Z.
    void plate(std::span<const Vec2> outline, float t, MaterialId mat) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        uint32_t n = outline.size();
        for (float s : {1.f, -1.f}) {
            uint32_t base = m.positions.size();
            for (auto p : outline) {
                m.positions.push_back({p.x, p.y, s * t * .5f});
                m.normals.push_back({0, 0, s});
                m.uvs.push_back(p);
            }
            for (uint32_t i = 1; i + 1 < n; ++i)
                if (s > 0) m.indices.insert(m.indices.end(), {base, base + i, base + i + 1});
                else m.indices.insert(m.indices.end(), {base, base + i + 1, base + i});
        }
        for (uint32_t i = 0; i < n; ++i) {
            Vec2 p = outline[i], q = outline[(i + 1) % n];
            Vec3 out = normalize(Vec3{q.y - p.y, p.x - q.x, 0});
            uint32_t base = m.positions.size();
            for (Vec3 v : {Vec3{p.x, p.y, -t * .5f}, Vec3{q.x, q.y, -t * .5f}, Vec3{q.x, q.y, t * .5f},
                           Vec3{p.x, p.y, t * .5f}}) {
                m.positions.push_back(v);
                m.normals.push_back(out);
                m.uvs.push_back({v.x, v.z});
            }
            m.indices.insert(m.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
        }
        add(m);
    }
    // Pressed sheet between four corners, counterclockwise from the outside.
    // Dents vanish at the welded border.
    void sheet(Vec3 a, Vec3 b, Vec3 c, Vec3 d, float t, MaterialId mat, float dent = .006f) const {
        Vec3 n = normalize(cross(b - a, d - a));
        int nu = std::clamp(int(length(b - a) / .16f), 1, 40), nv = std::clamp(int(length(d - a) / .16f), 1, 40);
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        for (float s : {1.f, -1.f}) {
            uint32_t base = m.positions.size();
            for (int j = 0; j <= nv; ++j)
                for (int i = 0; i <= nu; ++i) {
                    float u = float(i) / nu, v = float(j) / nv;
                    Vec3 p = lerp(lerp(a, b, u), lerp(d, c, u), v);
                    float free = 16 * u * (1 - u) * v * (1 - v);
                    p += n * (free * dent * (1.6f * gradient_noise(p * 1.9f) + gradient_noise(p * 5)));
                    m.positions.push_back(p + n * (s > 0 ? 0 : -t));
                    m.uvs.push_back({u * length(b - a), v * length(d - a)});
                    if (i == nu || j == nv) continue;
                    uint32_t k = base + j * (nu + 1) + i, up = k + nu + 1;
                    if (s > 0) m.indices.insert(m.indices.end(), {k, k + 1, up + 1, k, up + 1, up});
                    else m.indices.insert(m.indices.end(), {k, up + 1, k + 1, k, up, up + 1});
                }
        }
        std::array<Vec3, 4> ring{a, b, c, d};
        for (int i = 0; i < 4; ++i) {
            Vec3 p = ring[i], q = ring[(i + 1) % 4];
            uint32_t base = m.positions.size();
            for (Vec3 v : {p - n * t, q - n * t, q, p}) {
                m.positions.push_back(v);
                m.uvs.push_back({});
            }
            m.indices.insert(m.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
        }
        add(m);
    }
    // Revolve (radius, z) about local Z. Bends sharper than 35 degrees keep a crease.
    void lathe(std::span<const Vec2> rz, int sides, MaterialId mat) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        auto normal = [&](size_t j) {
            Vec2 d = rz[j + 1] - rz[j];
            return Vec2{d.y, -d.x} / std::max(length(d), 1e-6f);
        };
        for (size_t j = 0; j + 1 < rz.size(); ++j) {
            Vec2 n = normal(j), n0 = n, n1 = n;
            if (j && dot(normal(j - 1), n) > .82f) n0 = normal(j - 1) + n;
            if (j + 2 < rz.size() && dot(normal(j + 1), n) > .82f) n1 = normal(j + 1) + n;
            uint32_t base = m.positions.size();
            for (int i = 0; i <= sides; ++i) {
                float a = i == sides ? 0 : kTwoPi * i / sides;
                Vec3 dir{std::cos(a), std::sin(a), 0};
                for (int e = 0; e < 2; ++e) {
                    Vec2 p = rz[j + e], nn = e ? n1 : n0;
                    m.positions.push_back(dir * p.x + Z * p.y);
                    m.normals.push_back(normalize(dir * nn.x + Z * nn.y));
                    m.uvs.push_back({float(i) / sides, p.y});
                }
                if (i == sides) continue;
                uint32_t k = base + 2 * i;
                m.indices.insert(m.indices.end(), {k, k + 2, k + 3, k, k + 3, k + 1});
            }
        }
        add(m);
    }
    void lathe(std::initializer_list<Vec2> rz, int sides, MaterialId mat) const {
        lathe(std::span<const Vec2>(rz.begin(), rz.size()), sides, mat);
    }
};

struct Yard {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    std::deque<Mesh> shop{}; // Stable addresses while several parts are open
    float wear = saturate(.2f * env.age + .85f * env.weathering);

    MaterialId finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0,
                      B base = B::StandingSeamSteel) {
        auto m = asset.custom_materials.get(mat_id(base));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        if (metal < .3f) {
            m.anisotropy = 0;
            m.weathering_tint = rgb * .45f + Vec3{.034f, .026f, .018f};
        }
        return asset.custom_materials.register_material(m);
    }
    Weld group(const char* name, PartId part) {
        auto& m = shop.emplace_back();
        m.name = name;
        m.default_part = part;
        return {&m, part};
    }
    InstanceGroup stock(Prototype p) {
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(p));
        return g;
    }
    void place(InstanceGroup& g) {
        if (g.count()) asset.instances.push_back(std::move(g));
    }

    // Crushed rock with flat cleavage faces.
    Mesh chip(Seed key, float size, int detail, MaterialId mat, PartId part) const {
        Rng r(key.child("shape"));
        RockOptions o;
        o.subdivisions = detail;
        o.fracture_planes = 9;
        o.fracture_strength = .56f;
        o.ridge_strength = .24f;
        o.micro_roughness = .05f;
        o.flatten_bottom = .06f;
        o.material = mat;
        o.part = part;
        float b = r.range(.62f, .98f), c = r.range(.46f, .8f);
        Mesh rock = geom_ops::make_displaced_rock(key, Vec3{1, b, c} * (.5f * size), o), m;
        m.default_material = mat;
        m.default_part = part;
        for (auto i : rock.indices) {
            m.indices.push_back(m.positions.size());
            m.positions.push_back(rock.positions[i]);
        }
        geom_ops::compute_normals(m);
        return m;
    }
    // A raft of loose stone about one size class wide, laid tangent to the
    // slope. Overlapping rafts hide their own outlines.
    Prototype raft(Seed key, float radius, int count, float lo, float hi, MaterialId mat, PartId part) const {
        Prototype p;
        p.name = "Loose aggregate";
        Mesh& m = p.meshes.emplace_back();
        for (int i = 0; i < count; ++i) {
            Seed k = key.child("stone", i);
            Rng r(k);
            Vec2 d = r.disk() * radius;
            float s = lo * std::pow(hi / lo, std::pow(r.uniform(), 1.9f));
            float yaw = r.uniform() * kTwoPi, tilt = r.range(-.7f, .7f), tone = r.range(-.95f, .8f);
            geom_ops::append_mesh(m, chip(k, s, s > .55f * hi ? 1 : 0, mat, part),
                                  Mat4::translation({d.x, d.y, .14f * s}) * Mat4::rotation_z(yaw) *
                                      Mat4::rotation_x(tilt),
                                  tone);
        }
        return p;
    }
    // Settled rock flour, wheel splash and corrosion belong to the assembled
    // machine, so blend them into the finish at the welded vertices.
    void soil(Mesh& m, Vec3 flour, float nir, float settle, float splash, float rust, Vec3 run = Vec3(1)) const {
        if (!m.vertex_albedo.empty()) return;
        m.vertex_albedo.assign(m.positions.size(), {});
        for (size_t f = 0; f < m.triangle_count(); ++f) {
            auto& mat = asset.custom_materials.get(f < m.face_materials.size() ? m.face_materials[f]
                                                                              : m.default_material);
            Vec4 base(mat.reflectance.to_linear_srgb(), mat.reflectance.nir_850nm());
            for (int k = 0; k < 3; ++k) m.vertex_albedo[m.indices[3 * f + k]] = base;
        }
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i], n = m.normals[i];
            float blotch = fbm(p * run * 1.3f, 3), fine = gradient_noise(p * run * 7.3f);
            float corroded = saturate(rust * wear * smoothstep(.2f, .46f, blotch + .55f * fine + .14f * m.attrs[i].drip_factor));
            float lying = smoothstep(.25f, .93f, n.z) * settle * (.72f + .7f * fine + .5f * blotch);
            float mud = splash * std::exp(-std::max(0.f, p.z) / .55f) * (.8f + fine);
            float film = .055f * settle * (1 + 1.4f * blotch);
            float cover = saturate(std::max({lying, mud, film})) * (1 - .4f * env.moisture);
            auto& c = m.vertex_albedo[i];
            c = c * (1 - corroded) + Vec4(.148f, .058f, .025f, .19f) * corroded;
            c = c * (1 - cover) + Vec4(flour, nir) * cover;
            m.attrs[i].wear = saturate(m.attrs[i].wear + wear * .35f);
        }
    }
    void assemble() {
        for (auto& m : shop)
            if (!m.empty()) asset.meshes.push_back(std::move(m));
        shop.clear();
    }
    void seal() {
        for (auto& m : asset.meshes) {
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.vertex_albedo.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
        }
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }
};

struct Headframe : Yard {
    float deck = clampf(params.get_float("height", 26), 16, 40) - 4.4f; // Sheave floor elevation
    float R = 1.75f;                                                   // Sheave pitch radius
    Vec3 hub{R, 0, deck + 2.02f};
    Vec3 winder{19.f, 0, 1.75f};
    float binX = -6.15f, binTop = 9.3f;
    Vec3 shift = Rng(seed.child("grain")).unit_sphere() * 23;

    PartId framePart = asset.register_part("Riveted headframe", "structure.tower");
    PartId legPart = asset.register_part("Inclined backlegs", "structure.tower");
    PartId sheavePart = asset.register_part("Sheave wheels", "structure.machinery");
    PartId ropePart = asset.register_part("Hoist ropes", "structure.cable");
    PartId deckPart = asset.register_part("Sheave deck and ladders", "structure.platform");
    PartId pierPart = asset.register_part("Concrete piers and collar", "structure.foundation");
    PartId wallPart = asset.register_part("Collar house siding", "building.wall");
    PartId roofPart = asset.register_part("Corrugated roofing", "building.roof");
    PartId openPart = asset.register_part("Doors and windows", "building.door");
    PartId binPart = asset.register_part("Ore bin", "structure.hopper");
    PartId skipPart = asset.register_part("Skip and guides", "structure.machinery");
    PartId winderPart = asset.register_part("Winder drum", "structure.machinery");
    PartId orePart = asset.register_part("Broken ore and waste", "geology.talus");
    PartId weedPart = asset.register_part("Yard weeds", "vegetation.grass");

    MaterialId iron = finish("red_lead_paint",
                             clamp(Vec3{params.get_float("paint_r", .118f), params.get_float("paint_g", .034f),
                                        params.get_float("paint_b", .021f)},
                                   0, .8f),
                             .19f, .66f);
    MaterialId zinc = finish("weathered_zinc", {.235f, .25f, .255f}, .21f, .5f, .72f, B::GalvanizedSteel);
    MaterialId sheetIron = finish("corroded_galvanized", {.215f, .222f, .218f}, .22f, .62f, .4f, B::GalvanizedSteel);
    MaterialId cable = finish("greased_wire_rope", {.052f, .048f, .042f}, .07f, .5f, .55f, B::GalvanizedSteel);
    MaterialId bare = finish("worn_groove_steel", {.27f, .262f, .25f}, .25f, .36f, .82f, B::GalvanizedSteel);
    MaterialId safety = finish("faded_guard_yellow", {.54f, .28f, .02f}, .5f, .55f);
    MaterialId machine = finish("winder_green", {.026f, .07f, .046f}, .11f, .45f);
    MaterialId dark = mat_id(B::DarkInterior);
    MaterialId timber = mat_id(B::WeatheredTimber);
    MaterialId concrete = mineral("aged_pier_concrete", {.205f, .191f, .163f}, .24f, 27);
    MaterialId ore = mineral("broken_ore", {.112f, .092f, .073f}, .15f, 44);
    MaterialId fines = mineral("ore_fines", {.108f, .087f, .066f}, .145f, 34);
    InstanceGroup rivets{}, tiles{};
    std::array<InstanceGroup, 5> raftFine{}, raftCoarse{};
    std::array<InstanceGroup, 6> clast{};

    MaterialId mineral(const char* name, Vec3 rgb, float nir, float scale) {
        auto m = asset.custom_materials.get(mat_id(B::SierraGranite));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.bump_scale = scale;
        m.micro_detail = MicroDetailType::LimeMortar;
        m.roughness = .92f;
        m.weathering_tint = rgb * Vec3{.62f, .56f, .47f};
        return asset.custom_materials.register_material(m);
    }
    void rivet(const Weld& w, Vec3 p, Vec3 n, float size = 1) {
        auto f = Basis::from_normal(n);
        InstanceState st;
        st.part_override = w.part;
        rivets.add(w.frame * Mat4::from_basis(f.tangent, f.bitangent, f.normal, p) * Mat4::scale(size), st);
    }
    // Bar grating on a 30 mm pitch, one half metre tile per instance.
    Prototype grating_tile() const {
        Prototype p;
        p.name = "Bar grating";
        Weld w{&p.meshes.emplace_back(), deckPart};
        for (int i = 0; i < 16; ++i) w.box({0, -.234f + .03125f * i, -.016f}, {.5f, .005f, .032f}, zinc);
        for (int i = 0; i < 5; ++i) w.box({-.2f + .1f * i, 0, -.004f}, {.007f, .5f, .007f}, zinc);
        return p;
    }
    void floor(const Weld& w, Vec2 lo, Vec2 hi, float z) {
        int nx = std::max(1, int(std::round((hi.x - lo.x) / .5f))), ny = std::max(1, int(std::round((hi.y - lo.y) / .5f)));
        float sx = (hi.x - lo.x) / nx, sy = (hi.y - lo.y) / ny;
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i)
                tiles.add(w.frame * move(lo.x + (i + .5f) * sx, lo.y + (j + .5f) * sy, z) *
                          Mat4::scale({2 * sx, 2 * sy, 1}));
    }
    void guard(const Weld& w, std::initializer_list<Vec3> path) const {
        const Vec3* p = path.begin();
        for (size_t i = 0; i + 1 < path.size(); ++i) {
            Vec3 a = p[i], b = p[i + 1];
            int n = std::max(1, int(std::ceil(length(b - a) / 1.35f)));
            for (float z : {1.07f, .56f}) w.rod(a + Z * z, b + Z * z, .021f, safety, 10);
            for (int k = 0; k <= n; ++k) {
                Vec3 q = lerp(a, b, float(k) / n);
                w.rod(q - Z * .06f, q + Z * 1.07f, .021f, safety, 10);
            }
            w.bar(a + Z * .055f, b + Z * .055f, .006f, .11f, safety);
        }
    }
    Vec3 leg(float sx, float sy, float z) const {
        float t = z / deck;
        return {sx * lerpf(1.85f, 1.34f, t), sy * lerpf(1.85f, 1.42f, t), z};
    }

    // Two channels tied by riveted lacing bars.
    void laced(const Weld& w, Vec3 a, Vec3 b, float size, Vec3 up) {
        auto s = w.at(along(a, b, up));
        float l = length(b - a), half = size * .5f;
        for (float e : {-1.f, 1.f}) s.channel({0, e * half, 0}, {l, e * half, 0}, size, .085f, -e, iron);
        int n = std::max(2, int(l / (size * 1.05f)));
        for (float f : {-1.f, 1.f})
            for (int i = 0; i < n; ++i) {
                float x0 = l * (i + .06f) / n, x1 = l * (i + .94f) / n, e = i % 2 ? 1 : -1;
                Vec3 p{x0, -e * (half - .03f), f * (half + .006f)}, q{x1, e * (half - .03f), f * (half + .006f)};
                s.bar(p, q, .055f, .009f, iron);
                rivet(s, p + Z * (f * .005f), Z * f);
                rivet(s, q + Z * (f * .005f), Z * f);
            }
        for (float x : {.2f, l - .2f})
            for (float f : {-1.f, 1.f}) s.box({x, 0, f * (half + .008f)}, {.42f, size + .02f, .012f}, iron);
    }
    void tower() {
        auto w = group("Shaft tower", framePart);
        std::vector<float> levels;
        int panels = std::max(3, int(std::round(deck / 4.35f)));
        for (int i = 0; i <= panels; ++i) levels.push_back(i ? deck * std::pow(float(i) / panels, .97f) : .5f);
        for (float sx : {-1.f, 1.f})
            for (float sy : {-1.f, 1.f}) {
                Vec3 a = leg(sx, sy, .5f), b = leg(sx, sy, deck);
                w.wide_flange(a, b, .36f, .32f, iron, X);
                auto s = w.at(along(a, b, X));
                float l = length(b - a);
                for (float x = .1f; x < l; x += .21f)
                    for (float e : {-.115f, .115f})
                        for (float f : {-1.f, 1.f}) rivet(s, {x, e, f * .18f}, Z * f);
                // Cover plates lap every field splice.
                for (size_t i = 1; i + 1 < levels.size(); ++i)
                    for (float f : {-1.f, 1.f})
                        s.box({levels[i] - .5f + .9f, 0, f * .19f}, {.8f, .3f, .018f}, iron, .003f);
            }
        for (int side = 0; side < 4; ++side) {
            bool alongX = side < 2;
            float s = side % 2 ? 1 : -1;
            auto corner = [&](float e, float z) { return alongX ? leg(e, s, z) : leg(s, e, z); };
            Vec3 out = alongX ? Y * s : X * s;
            for (int i = 0; i <= panels; ++i) {
                float z = levels[i];
                Vec3 a = corner(-1, z), b = corner(1, z);
                if (i) w.channel(a + out * .1f, b + out * .1f, .24f, .08f, 1, iron);
                if (i == panels) continue;
                float z1 = levels[i + 1];
                Vec3 c = corner(-1, z1), d = corner(1, z1);
                w.angle(a + out * .15f, d + out * .15f, .11f, iron, out);
                w.angle(b + out * .17f, c + out * .17f, .11f, iron, out);
                Vec3 mid = (a + b + c + d) * .25f + out * .165f;
                auto face = [&](Vec3 p) { return Mat4::from_basis(cross(Z, out), Z, out, p); };
                std::array<Vec2, 6> star{{{-.26f, -.12f}, {.26f, -.12f}, {.32f, 0}, {.26f, .12f}, {-.26f, .12f}, {-.32f, 0}}};
                w.at(face(mid)).plate(star, .012f, iron);
                for (float u : {-.2f, -.07f, .07f, .2f}) rivet(w.at(face(mid)), {u, .05f * (u > 0 ? 1 : -1), .006f}, Z);
                for (Vec3 p : {a, b, c, d}) {
                    float hx = dot(p - mid, cross(Z, out)) > 0 ? -1.f : 1.f, hz = p.z < mid.z ? 1.f : -1.f;
                    std::array<Vec2, 5> gusset{{{0, 0}, {.5f, 0}, {.5f, .16f}, {.2f, .52f}, {0, .52f}}};
                    if (hx * hz < 0) std::reverse(gusset.begin(), gusset.end());
                    for (auto& q : gusset) q = {q.x * hx - .06f * hx, q.y * hz - .04f * hz};
                    auto g = w.at(face(p + out * .14f));
                    g.plate(gusset, .014f, iron);
                    for (Vec2 q : {Vec2{.08f, .08f}, Vec2{.08f, .24f}, Vec2{.08f, .4f}, Vec2{.24f, .08f}, Vec2{.4f, .08f}, Vec2{.24f, .26f}})
                        rivet(g, {hx * (q.x - .02f), hz * q.y, .007f}, Z);
                }
            }
        }
    }
    void backlegs() {
        auto w = group("Backlegs", legPart);
        auto at = [&](float s, float t) {
            return lerp(Vec3{3.5f, s * 1.5f, deck - .1f}, Vec3{3.5f + deck * .43f, s * 2.75f, .95f}, t);
        };
        for (float s : {-1.f, 1.f}) {
            laced(w, at(s, 0), at(s, 1), .44f, Y);
            // Horizontal ties hand rope thrust back to the shaft tower.
            for (float z : {deck * .43f, deck * .72f}) {
                float t = (deck - .1f - z) / (deck - 1.05f);
                laced(w, leg(1, s, z), at(s, t), .26f, Z);
            }
        }
        for (int i = 0; i < 4; ++i) {
            float t0 = .06f + .235f * i, t1 = t0 + .235f;
            w.channel(at(-1, t0), at(1, t0), .2f, .07f, 1, iron);
            w.angle(at(-1, t0), at(1, t1), .1f, iron);
            w.angle(at(1, t0), at(-1, t1), .1f, iron);
        }
        w.channel(at(-1, 1), at(1, 1), .2f, .07f, 1, iron);
        auto piers = group("Battered piers", pierPart);
        for (float s : {-1.f, 1.f}) {
            Vec3 foot = at(s, 1);
            block(piers, {foot.x + .12f, foot.y, 0}, {2.5f, 1.9f}, {1.5f, 1.2f}, -1.2f, .84f);
            auto base = w.at(along(foot, at(s, .9f), X) * Mat4::translation({-.06f, 0, 0}));
            base.box({0, 0, 0}, {.05f, .95f, .85f}, iron, .006f);
            for (float y : {-.38f, .38f})
                for (float z : {-.32f, .32f}) {
                    base.rod({-.12f, y, z}, {.13f, y, z}, .022f, bare, 8);
                    base.rod({.025f, y, z}, {.06f, y, z}, .042f, iron, 6);
                }
            for (float y : {-.27f, .27f}) base.box({.18f, y, 0}, {.36f, .016f, .62f}, iron);
        }
        for (float sx : {-1.f, 1.f})
            for (float sy : {-1.f, 1.f}) {
                Vec3 foot = leg(sx, sy, 0);
                block(piers, foot, {1.2f, 1.2f}, {.86f, .86f}, -1.1f, .47f);
                w.box({foot.x, foot.y, .49f}, {.62f, .62f, .04f}, iron, .005f);
            }
    }
    // Frustum poured in lifts, with form board shadow lines.
    void block(const Weld& w, Vec3 c, Vec2 lo, Vec2 hi, float z0, float z1) const {
        int lifts = 4;
        for (int i = 0; i < lifts; ++i) {
            float t0 = float(i) / lifts, t1 = float(i + 1) / lifts;
            auto ring = [&](float t, float grow) {
                Vec2 h{lerpf(lo.x, hi.x, t) * .5f + grow, lerpf(lo.y, hi.y, t) * .5f + grow};
                float z = lerpf(z0, z1, t);
                return std::array<Vec3, 4>{{{c.x - h.x, c.y - h.y, z}, {c.x + h.x, c.y - h.y, z}, {c.x + h.x, c.y + h.y, z}, {c.x - h.x, c.y + h.y, z}}};
            };
            auto a = ring(t0, .006f), b = ring(t1, .006f);
            for (int k = 0; k < 4; ++k) {
                int n = (k + 1) % 4;
                w.sheet(a[k], a[n], b[n], b[k], .05f, concrete, .009f);
            }
            if (i + 1 == lifts) w.sheet(b[0], b[1], b[2], b[3], .05f, concrete, .012f);
        }
    }

    void sheaves() {
        auto f = group("Sheave bearers", framePart);
        for (float s : {-1.f, 1.f}) {
            for (float y : {.16f, 1.2f})
                f.wide_flange({-1.75f, s * y, deck + .22f}, {4.1f, s * y, deck + .22f}, .44f, .2f, iron);
            // Maintenance gantry straddling the wheels.
            float y = s * 1.62f, top = deck + 4.32f;
            for (float x : {hub.x - 1.5f, hub.x + 1.5f}) f.wide_flange({x, y, deck + .1f}, {hub.x + (x - hub.x) * .14f, y, top}, .18f, .16f, iron, X);
            f.wide_flange({hub.x - .82f, y, deck + 2.05f}, {hub.x + .82f, y, deck + 2.05f}, .14f, .1f, iron);
            f.box({hub.x, y, top - .06f}, {.62f, .02f, .36f}, iron, .004f);
        }
        f.wide_flange({hub.x, -2.05f, deck + 4.38f}, {hub.x, 2.05f, deck + 4.38f}, .26f, .16f, iron);
        f.box({hub.x, .75f, deck + 4.16f}, {.26f, .2f, .16f}, safety, .015f);
        for (float x : {-1.75f, hub.x + 2.35f})
            f.wide_flange({x, -1.9f, deck + .2f}, {x, 1.9f, deck + .2f}, .4f, .18f, iron);

        for (float s : {-1.f, 1.f}) {
            auto w = group("Spoked sheave", sheavePart)
                         .at(Mat4::translation({hub.x, s * .68f, hub.z}) * Mat4::rotation_x(kHalfPi) *
                             Mat4::rotation_z(.17f * s));
            // Rope groove worn bright between painted flanges.
            w.lathe({{R - .2f, -.05f}, {R - .16f, -.085f}, {R + .11f, -.105f}, {R + .115f, -.085f}}, 88, iron);
            w.lathe({{R + .115f, -.085f}, {R + .018f, -.03f}, {R, 0}, {R + .018f, .03f}, {R + .115f, .085f}}, 88, bare);
            w.lathe({{R + .115f, .085f}, {R + .11f, .105f}, {R - .16f, .085f}, {R - .2f, .05f}, {R - .2f, -.05f}}, 88, iron);
            w.lathe({{0, -.27f}, {.15f, -.27f}, {.17f, -.25f}, {.17f, -.2f}, {.34f, -.19f}, {.34f, -.13f}, {.2f, -.11f},
                     {.2f, .11f}, {.34f, .13f}, {.34f, .19f}, {.17f, .2f}, {.17f, .25f}, {.15f, .27f}, {0, .27f}},
                    36, iron);
            for (int i = 0; i < 24; ++i) {
                float a = kTwoPi * i / 24, e = i % 2 ? 1 : -1;
                Vec3 d{std::cos(a), std::sin(a), 0};
                w.cone(d * .27f + Z * (e * .16f), d * (R - .17f) + Z * (e * .035f), .034f, .027f, iron, 10);
                w.rod(d * (R - .25f) + Z * (e * .04f), d * (R - .15f) + Z * (e * .03f), .05f, iron, 10);
                rivet(w, d * (R - .05f) + Z * (e * .098f), Z * e, 1.3f);
            }
            auto a = group("Sheave axle", sheavePart).at(Vec3{hub.x, s * .68f, hub.z});
            a.rod({0, -.62f, 0}, {0, .62f, 0}, .095f, bare, 24);
            for (float e : {-.52f, .52f}) {
                a.box({0, e, -.2f}, {.78f, .22f, .16f}, machine, .02f);
                a.at(Mat4::translation({0, e, 0}) * Mat4::rotation_x(kHalfPi)).lathe({{0, -.13f}, {.17f, -.12f}, {.2f, -.1f}, {.2f, .1f}, {.17f, .12f}, {0, .13f}}, 24, machine);
                a.box({0, e, .2f}, {.07f, .07f, .06f}, safety, .01f);
                a.box({0, e, -.93f}, {.6f, .2f, 1.3f}, iron, .01f);
                a.box({0, e, -.93f}, {1.15f, .03f, 1.3f}, iron);
                a.box({0, e, -.29f}, {1.2f, .28f, .03f}, iron, .005f);
            }
        }
    }
    void platforms() {
        auto w = group("Sheave deck", deckPart).at(Z * (deck + .47f));
        float x0 = -2.05f, x1 = hub.x + 2.6f, y = 2.25f;
        for (float s : {-1.f, 1.f}) {
            floor(w, {x0, s > 0 ? 1.22f : -y}, {x1, s > 0 ? y : -1.22f}, 0);
            w.channel({x0, s * y, -.09f}, {x1, s * y, -.09f}, .18f, .07f, -s, iron);
            for (float x : {x0 + .1f, .2f, hub.x, 3.2f, x1 - .1f}) w.channel({x, s * 1.2f, -.1f}, {x, s * y, -.1f}, .14f, .06f, 1, iron);
        }
        floor(w, {x0, -1.22f}, {-.62f, 1.22f}, 0);
        floor(w, {x1 - .65f, -1.22f}, {x1, 1.22f}, 0);
        guard(w, {{x0, -y, 0}, {x1, -y, 0}, {x1, y, 0}, {-.7f, y, 0}});
        guard(w, {{x0, -y, 0}, {x0, y, 0}, {-1.5f, y, 0}});

        // Landings break the caged climb on the lit face of the tower.
        float rest = deck * .46f;
        std::array<float, 3> stops{6.05f, std::max(rest, 8.6f), deck * .72f};
        auto v = group("Ladderway", deckPart);
        float x = -1.1f;
        for (size_t i = 0; i < stops.size(); ++i) {
            float z = stops[i] + .2f, y0 = leg(0, 1, z).y + .26f, y1 = y0 + 1.15f;
            floor(v, {-1.75f, y0}, {1.75f, y1}, z);
            v.channel({-1.75f, y1, z - .08f}, {1.75f, y1, z - .08f}, .15f, .06f, -1, iron);
            for (float u : {-1.7f, 0.f, 1.7f}) {
                v.channel({u, y0 - .12f, z - .1f}, {u, y1, z - .1f}, .12f, .05f, 1, iron);
                v.angle({u, y0 - .1f, z - 1}, {u, y1 - .1f, z - .15f}, .07f, iron);
            }
            guard(v, {{-1.75f, y0, z}, {-1.75f, y1, z}, {1.75f, y1, z}, {1.75f, y0, z}});
            float next = i + 1 < stops.size() ? stops[i + 1] + 1.3f : deck + 1.55f;
            float side = i % 2 ? -x : x, yb = y0 + .16f, yt = leg(0, 1, next).y + .42f;
            Vec3 a{side, yb, z}, b{side, i + 1 < stops.size() ? yt : 2.33f, next};
            for (float e : {-.22f, .22f}) v.rod(a + X * e, b + X * e, .022f, safety, 8);
            int rungs = int((next - z) / .3f);
            for (int k = 1; k < rungs; ++k) {
                Vec3 p = lerp(a, b, float(k) / rungs);
                v.rod(p - X * .22f, p + X * .22f, .012f, safety, 6);
            }
            for (int k = 8; k < rungs; k += 4) {
                Vec3 p = lerp(a, b, float(k) / rungs), last = p + X * .24f;
                for (int q = 1; q <= 8; ++q) {
                    float t = kPi * q / 8;
                    Vec3 e = p + Vec3{.36f * std::cos(t) * (q == 8 ? .67f : 1.f), .7f * std::sin(t), 0};
                    v.bar(last, e, .006f, .05f, safety);
                    last = e;
                }
            }
            for (int q = 1; q < 6; ++q) {
                float t = kPi * q / 6;
                Vec3 off{.36f * std::cos(t), .7f * std::sin(t), 0};
                v.bar(lerp(a, b, 8.f / rungs) + off, lerp(a, b, .97f) + off, .035f, .006f, safety, off);
            }
        }
    }

    void hoist() {
        auto& c = asset.curves.emplace_back();
        c.name = "Locked coil hoist ropes";
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = cable;
        c.part = ropePart;
        for (float s : {-1.f, 1.f}) {
            float y = s * .68f, drumY = s * .55f, r = .021f;
            float skipTop = s > 0 ? deck * .53f + 2.55f : -1.2f;
            std::vector<Vec3> p;
            for (int k = 0; k <= 10; ++k) p.push_back({0, y, lerpf(skipTop, hub.z, k / 10.f)});
            // Tangent off the top of the sheave toward the winding drum.
            float drumR = 1.05f, dx = winder.x - hub.x, dz = winder.z - hub.z;
            float d = std::hypot(dx, dz), slope = std::atan2(dz, dx), lead = std::asin((R - drumR) / d);
            float off = slope + kHalfPi - lead;
            for (float a = kPi - .12f; a > off; a -= .12f) p.push_back(hub + Vec3{R * std::cos(a), y, R * std::sin(a)});
            Vec3 from = hub + Vec3{R * std::cos(off), y, R * std::sin(off)};
            Vec3 to = winder + Vec3{drumR * std::cos(off), drumY, drumR * std::sin(off)};
            for (int k = 0; k <= 24; ++k) {
                float t = k / 24.f;
                p.push_back(lerp(from, to, t) - Z * (.62f * t * (1 - t)));
            }
            for (float a = off - .2f; a > off - 2.4f; a -= .2f) p.push_back(winder + Vec3{drumR * std::cos(a), drumY, drumR * std::sin(a)});
            c.add_strand(p, std::vector<float>(p.size(), r));
        }
        auto g = group("Skip and shaft guides", skipPart);
        for (float s : {-1.f, 1.f}) {
            float y = s * .68f;
            for (float x : {-.72f, .72f}) g.box({x, y, deck * .5f}, {.13f, .16f, deck - .8f}, timber, .008f);
        }
        for (float z = 3; z < deck; z += 2.9f)
            for (float x : {-.84f, .84f}) {
                float yy = leg(1, 1, z).y;
                g.bar({x, -yy, z}, {x, yy, z}, .1f, .16f, iron);
            }
        auto k = g.at(Vec3{0, .68f, deck * .53f});
        for (float e : {-1.f, 1.f}) {
            k.box({0, e * .47f, .85f}, {1.1f, .014f, 1.7f}, bare);
            k.box({e * .55f, 0, .85f}, {.014f, .94f, 1.7f}, bare);
            k.bar({0, e * .5f, 0}, {0, e * .5f, 2.3f}, .16f, .05f, iron, X);
            for (float z : {.1f, .85f, 1.62f}) k.box({0, e * .49f, z}, {1.16f, .05f, .07f}, iron);
        }
        k.box({0, 0, 1.45f}, {1.06f, .9f, .1f}, fines);
        k.wide_flange({0, -.54f, 2.35f}, {0, .54f, 2.35f}, .2f, .12f, iron);
        k.cone({0, 0, 2.4f}, {0, 0, 2.75f}, .07f, .03f, iron, 12);
        // Dump chute between the skip and the bin mouth.
        auto w = group("Dump chute", binPart);
        Vec3 a{-1.2f, 0, deck * .53f + .3f}, b{binX + 1.5f, 0, binTop + .35f};
        float h = .75f, half = 1.1f;
        w.sheet({b.x, -half, b.z}, {a.x, -half, a.z}, {a.x, half, a.z}, {b.x, half, b.z}, .012f, iron, .02f);
        w.sheet({b.x, -half, b.z}, {a.x, -half, a.z}, {a.x, -half, a.z + h}, {b.x, -half, b.z + h}, .012f, iron, .02f);
        w.sheet({a.x, half, a.z}, {b.x, half, b.z}, {b.x, half, b.z + h}, {a.x, half, a.z + h}, .012f, iron, .02f);
        for (float t : {.05f, .35f, .65f, .95f}) {
            Vec3 p = lerp(a, b, t);
            for (float s : {-1.f, 1.f}) w.angle({p.x, s * (half + .02f), p.z - .08f}, {p.x, s * (half + .02f), p.z + h}, .07f, iron, X);
            w.angle({p.x, -half, p.z - .04f}, {p.x, half, p.z - .04f}, .07f, iron);
        }
        for (float s : {-1.f, 1.f}) w.bar(leg(-1, s, a.z - 2), {a.x - 1.6f, s * half, lerp(a, b, .45f).z - .1f}, .09f, .09f, iron);
    }

    // Lapped corrugated sheets under a ceiling line, front on local -Y.
    template <class Top>
    void siding(const Weld& w, Seed key, float span, float low, Top&& top, MaterialId mat, Vec2 gap = {}, float lintel = 0) const {
        int n = std::max(1, int(std::round(span / .84f)));
        float width = span / n;
        for (int i = 0; i < n; ++i) {
            Rng r(key.child("sheet", i));
            float u = (i + .5f) * width - span * .5f;
            bool open = u > gap.x && u < gap.y;
            float z0 = open ? lintel : low, tilt = r.range(-.006f, .006f), tone = r.range(-.5f, .5f), lift = r.range(0, .006f);
            float height = top(u) - z0;
            if (height < .05f) continue;
            Mesh m = geom_ops::make_corrugated_sheet(width + .05f, 1, .0115f, .105f, 0, 40, std::max(3, int(height / .3f)), mat, w.part);
            for (auto& p : m.positions) {
                float v = p.y + .5f, x = u + p.x;
                float z = lerpf(z0, top(std::clamp(x, -span * .5f, span * .5f)), v);
                p = {x + tilt * z, -p.z - lift - .008f * smoothstep(width * .5f - .03f, width * .5f, p.x), z};
            }
            geom_ops::compute_normals(m);
            geom_ops::compute_tangents(m);
            w.add(m, {}, tone);
        }
    }
    void roofing(const Weld& w, Seed key, float span, float run, MaterialId mat) const {
        // Eave at the origin, slope climbing along local +Y.
        int n = std::max(1, int(std::round(span / .84f)));
        float width = span / n;
        for (int i = 0; i < n; ++i) {
            Rng r(key.child("sheet", i));
            float lift = r.range(.002f, .012f) + (r.chance(.1f + .3f * env.wind_damage) ? .05f : 0), tone = r.range(-.55f, .45f);
            Mesh m = geom_ops::make_corrugated_sheet(width + .06f, run, .0115f, .105f, 0, 42, std::max(4, int(run / .3f)), mat, w.part);
            for (auto& p : m.positions) p.z += lift * smoothstep(.2f, -.5f, p.y / run) + .008f * smoothstep(width * .5f - .03f, width * .5f, p.x);
            geom_ops::compute_normals(m);
            w.add(m, move((i + .5f) * width - span * .5f, run * .5f, .012f), tone);
        }
    }
    void collar_house() {
        auto w = group("Collar house walls", wallPart);
        auto r = group("Collar house roof", roofPart);
        auto o = group("Collar house openings", openPart);
        float half = 3.6f, core = 2.25f, eave = 3.35f, ridge = 4.25f, shroud = 6.1f;
        auto pent = [&](float u) { return std::abs(u) < core ? ridge : lerpf(ridge, eave, (std::abs(u) - core) / (half - core)); };
        auto flat = [&](float) { return eave; };
        std::array<Weld, 4> face{w.at(Mat4::rotation_z(kPi) * move(0, -half, 0)), w.at(Mat4::rotation_z(kHalfPi) * move(0, -half, 0)),
                                 w.at(move(0, -half, 0)), w.at(Mat4::rotation_z(-kHalfPi) * move(0, -half, 0))};
        siding(face[0], seed.child("front"), 2 * half, .12f, flat, sheetIron, {-1.3f, 1.7f}, 2.95f);
        siding(face[1], seed.child("east"), 2 * half, .12f, pent, sheetIron);
        siding(face[2], seed.child("back"), 2 * half, .12f, flat, sheetIron);
        siding(face[3], seed.child("west"), 2 * half, .12f, pent, sheetIron);
        float pitch = std::atan2(ridge - eave, half - core), run = std::hypot(ridge - eave, half - core) + .32f;
        for (float a : {0.f, kPi})
            roofing(r.at(Mat4::rotation_z(a) * move(0, -half - .24f, eave - .15f) * Mat4::rotation_x(pitch)), seed.child("roof", a > 0), 2 * half + .4f, run, sheetIron);
        for (float a : {kHalfPi, -kHalfPi})
            roofing(r.at(Mat4::rotation_z(a) * move(0, -half - .2f, ridge - .07f) * Mat4::rotation_x(.05f)), seed.child("saddle", a > 0), 2 * core + .1f, half - core + .2f, sheetIron);
        // Louvred shroud sheds rain off the shaft where the tower breaks out.
        for (int i = 0; i < 4; ++i) {
            auto s = w.at(Mat4::rotation_z(kHalfPi * i) * move(0, -core, 0));
            siding(s, seed.child("shroud", i), 2 * core, ridge - .15f, [&](float) { return shroud; }, sheetIron);
            s.box({0, -.03f, ridge + .02f}, {2 * core + .2f, .07f, .16f}, zinc);
            s.bar({-core, -.02f, shroud}, {core, -.02f, shroud}, .09f, .09f, zinc);
        }
        for (float sx : {-1.f, 1.f})
            for (float sy : {-1.f, 1.f}) {
                w.box({sx * (half + .012f), sy * (half + .012f), eave * .5f + .05f}, {.1f, .1f, eave - .1f}, zinc);
                w.box({sx * (half - .1f), sy * (half - .1f), eave * .5f}, {.13f, .13f, eave}, timber);
            }
        auto p = group("Shaft collar", pierPart);
        for (float s : {-1.f, 1.f}) {
            p.box({0, s * 3.62f, -.22f}, {7.45f, .26f, .72f}, concrete, .015f);
            p.box({s * 3.62f, 0, -.22f}, {.26f, 6.98f, .72f}, concrete, .015f);
        }
        p.box({0, 0, -.2f}, {6.98f, 6.98f, .5f}, concrete);
        p.box({0, 0, .07f}, {2.7f, 2.7f, .06f}, dark);
        for (float s : {-1.f, 1.f}) {
            p.box({s * 1.42f, 0, .2f}, {.22f, 3.05f, .34f}, timber, .01f);
            p.box({0, s * 1.42f, .2f}, {2.6f, .22f, .34f}, timber, .01f);
        }
        // Sliding door parked half open over a dark hoist room.
        auto d = o.at(Mat4::rotation_z(kPi) * move(0, -half, 0));
        d.box({.2f, -.075f, 3.05f}, {6.2f, .05f, .1f}, iron);
        siding(d.at(Vec3{1.35f, -.11f, 0}), seed.child("door"), 1.72f, .16f, [](float) { return 2.98f; }, sheetIron);
        for (float x : {.52f, 1.35f, 2.18f}) d.box({x, -.15f, 1.57f}, {.07f, .035f, 2.8f}, iron);
        for (float z : {.22f, 1.55f, 2.9f}) d.box({1.35f, -.152f, z}, {1.72f, .035f, .09f}, iron);
        for (float x : {.8f, 1.9f}) d.rod({x, -.12f, 3.05f}, {x, -.05f, 3.05f}, .06f, iron, 14);
        for (float x : {-1.24f, 2.06f}) d.box({x, 0, 1.55f}, {.16f, .14f, 2.9f}, timber, .008f);
        // Small panes on the working side.
        auto n = o.at(Mat4::rotation_z(kPi) * move(-2.55f, -half, 1.9f));
        n.box({0, .03f, 0}, {.98f, .03f, .98f}, dark);
        for (int i = 0; i < 9; ++i) {
            Rng q(seed.child("pane", i));
            if (q.chance(.18f + .3f * env.wind_damage)) continue;
            n.box({-.3f + .3f * (i % 3), -.03f, -.3f + .3f * (i / 3)}, {.27f, .006f, .27f}, mat_id(B::ArchitecturalGlass));
        }
        for (int i = 0; i < 4; ++i) {
            n.box({-.45f + .3f * i, -.035f, 0}, {.045f, .05f, .98f}, timber);
            n.box({0, -.037f, -.45f + .3f * i}, {.98f, .05f, .045f}, timber);
        }
        n.box({0, -.06f, -.53f}, {1.14f, .13f, .06f}, timber, .006f);
    }

    void ore_bin() {
        auto w = group("Ore bin frame", binPart);
        auto s = group("Ore bin siding", binPart);
        float hx = 2.0f, hy = 2.05f, floorZ = 4.7f, gate = 2.75f;
        auto piers = group("Bin footings", pierPart);
        for (float sx : {-1.f, 1.f})
            for (float sy : {-1.f, 1.f}) {
                Vec3 p{binX + sx * hx, sy * hy, 0};
                block(piers, p, {1, 1}, {.72f, .72f}, -.9f, .34f);
                w.box({p.x, p.y, .355f}, {.46f, .46f, .035f}, iron, .004f);
                w.wide_flange({p.x, p.y, .35f}, {p.x, p.y, binTop + .1f}, .26f, .24f, iron, X);
            }
        for (float z : {floorZ, 6.95f, binTop}) {
            for (float e : {-1.f, 1.f}) {
                w.channel({binX - hx, e * (hy + .06f), z}, {binX + hx, e * (hy + .06f), z}, .2f, .07f, e, iron);
                w.channel({binX + e * (hx + .06f), -hy, z}, {binX + e * (hx + .06f), hy, z}, .2f, .07f, -e, iron);
            }
        }
        for (float e : {-1.f, 1.f}) {
            for (float u : {-.66f, 0.f, .66f}) {
                w.channel({binX + u * hx, e * (hy + .05f), floorZ}, {binX + u * hx, e * (hy + .05f), binTop}, .13f, .06f, 1, iron, X);
                w.channel({binX + e * (hx + .05f), u * hy, floorZ}, {binX + e * (hx + .05f), u * hy, binTop}, .13f, .06f, 1, iron, Y);
            }
            // Knee braces leave the truck lane clear along Y.
            w.angle({binX + e * hx, -hy, .8f}, {binX + e * hx, hy, floorZ - .3f}, .11f, iron);
            w.angle({binX + e * hx, hy, .8f}, {binX + e * hx, -hy, floorZ - .3f}, .11f, iron);
            for (float k : {-1.f, 1.f}) w.bar({binX + k * hx, e * hy, 3.3f}, {binX + k * (hx - 1.1f), e * hy, floorZ - .12f}, .12f, .12f, iron);
        }
        auto top = [&](float) { return binTop - .05f; };
        for (int i = 0; i < 4; ++i) {
            bool end = i % 2;
            siding(s.at(move(binX, 0, 0) * Mat4::rotation_z(kHalfPi * i) * move(0, end ? -hx + .015f : -hy + .015f, 0)),
                   seed.child("bin", i), 2 * (end ? hy : hx), floorZ, top, sheetIron);
        }
        // Plate hopper and an undercut arc gate.
        std::array<Vec3, 4> hi{{{binX - hx, -hy, floorZ}, {binX + hx, -hy, floorZ}, {binX + hx, hy, floorZ}, {binX - hx, hy, floorZ}}};
        std::array<Vec3, 4> lo{{{binX - .5f, -.5f, gate}, {binX + .5f, -.5f, gate}, {binX + .5f, .5f, gate}, {binX - .5f, .5f, gate}}};
        for (int i = 0; i < 4; ++i) {
            int j = (i + 1) % 4;
            w.sheet(lo[i], lo[j], hi[j], hi[i], .014f, iron, .02f);
            Vec3 out = normalize(cross(lo[j] - lo[i], hi[i] - lo[i]));
            for (float t : {.3f, .6f, .88f}) w.bar(lerp(lo[i], hi[i], t) + out * .04f, lerp(lo[j], hi[j], t) + out * .04f, .014f, .09f, iron, out);
        }
        for (float e : {-1.f, 1.f}) w.box({binX, e * .52f, gate - .16f}, {1.1f, .03f, .42f}, iron);
        w.box({binX, 0, gate - .33f}, {.9f, 1, .05f}, bare, .01f);
        w.rod({binX + .3f, .2f, gate - .1f}, {binX + 1.3f, .2f, gate + .55f}, .055f, machine, 14);
        w.rod({binX - .6f, 0, gate - .05f}, {binX + .6f, 0, gate - .05f}, .04f, bare, 12);

        // Muck line slopes away from the dump chute.
        auto level = [&](float x, float y) {
            float d = std::hypot(x - 1.1f, y);
            return binTop - .55f - .52f * std::hypot(d, .4f) + .12f * gradient_noise(Vec3{x, y, 0} * 1.3f + shift);
        };
        Mesh m;
        m.default_material = fines;
        m.default_part = orePart;
        constexpr int n = 28;
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                float x = (2.f * i / n - 1) * (hx - .02f), y = (2.f * j / n - 1) * (hy - .02f);
                m.positions.push_back({binX + x, y, level(x, y)});
                if (i == n || j == n) continue;
                uint32_t a = j * (n + 1) + i, b = a + 1, d = a + n + 1, c = d + 1;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        group("Binned ore", orePart).add(m);
        for (int i = 0; i < 640; ++i) {
            Rng r(seed.child("muck", i));
            float x = r.range(-1.75f, 1.75f), y = r.range(-1.8f, 1.8f), yaw = r.uniform() * kTwoPi, tone = r.range(.6f, 1.3f);
            InstanceState st;
            st.tint_scale = Vec3{tone, tone * .97f, tone * .93f};
            raftCoarse[r.range_int(0, 4)].add(move(binX + x, y, level(x, y)) * Mat4::rotation_z(yaw), st);
        }
        auto g = group("Bin walkway", deckPart).at(Vec3{binX, 0, binTop + .12f});
        floor(g, {-hx - .1f, hy + .1f}, {hx + .1f, hy + .95f}, 0);
        g.channel({-hx - .1f, hy + .95f, -.08f}, {hx + .1f, hy + .95f, -.08f}, .15f, .06f, -1, iron);
        for (float u : {-hx, 0.f, hx}) g.angle({u, hy + .08f, -.95f}, {u, hy + .92f, -.12f}, .07f, iron);
        guard(g, {{-hx - .1f, hy + .1f, 0}, {-hx - .1f, hy + .95f, 0}, {hx + .1f, hy + .95f, 0}, {hx + .1f, hy + .1f, 0}});
        guard(g, {{-hx - .1f, hy, 0}, {-hx - .1f, -hy, 0}, {hx * .3f, -hy, 0}});
        Vec3 a{binX - hx - .45f, hy + .55f, 0}, b{binX - hx - .16f, hy + .55f, binTop + 1.2f};
        for (float e : {-.21f, .21f}) w.rod(a + Y * e, b + Y * e, .022f, safety, 8);
        for (float z = .35f; z < binTop + 1; z += .3f) {
            Vec3 p = lerp(a, b, z / b.z);
            w.rod(p - Y * .21f, p + Y * .21f, .012f, safety, 6);
        }
    }

    void winder_house() {
        auto w = group("Winder house walls", wallPart).at(Vec3{winder.x + .3f, 0, 0});
        auto r = group("Winder house roof", roofPart).at(Vec3{winder.x + .3f, 0, 0});
        auto o = group("Winder house openings", openPart).at(Vec3{winder.x + .3f, 0, 0});
        float hx = 2.7f, hy = 2.5f, eave = 3.0f, rise = .95f;
        auto gable = [&](float u) { return eave + rise * (1 - std::abs(u) / hy); };
        auto flat = [&](float) { return eave; };
        siding(w.at(Mat4::rotation_z(kPi) * move(0, -hy, 0)), seed.child("wa"), 2 * hx, .1f, flat, sheetIron, {.95f, 1.7f}, 2.2f);
        siding(w.at(move(0, -hy, 0)), seed.child("wb"), 2 * hx, .1f, flat, sheetIron);
        siding(w.at(Mat4::rotation_z(kHalfPi) * move(0, -hx, 0)), seed.child("wc"), 2 * hy, .1f, gable, sheetIron);
        siding(w.at(Mat4::rotation_z(-kHalfPi) * move(0, -hx, 0)), seed.child("wd"), 2 * hy, .1f, gable, sheetIron);
        float pitch = std::atan2(rise, hy), run = std::hypot(rise, hy) + .28f;
        for (float a : {0.f, kPi})
            roofing(r.at(Mat4::rotation_z(a) * move(0, -hy - .26f, eave - .1f) * Mat4::rotation_x(pitch)), seed.child("wr", a > 0), 2 * hx + .5f, run, sheetIron);
        r.bar({-hx - .25f, 0, eave + rise + .02f}, {hx + .25f, 0, eave + rise + .02f}, .3f, .035f, zinc);
        // Hoods shelter the rope slots without touching the ropes.
        for (float s : {-1.f, 1.f}) {
            auto h = r.at(Vec3{-1.75f, s * .56f, 0});
            float z0 = eave + .55f, z1 = eave + 1.75f;
            for (float e : {-1.f, 1.f}) {
                std::array<Vec2, 4> cheek{{{-.55f, z0}, {1.05f, z0}, {1.05f, z0 + .5f}, {-.55f, z1}}};
                h.at(Mat4::translation({0, e * .21f, 0}) * Mat4::from_basis(X, Z, -Y, {})).plate(cheek, .012f, zinc);
            }
            h.bar({-.58f, 0, z1 + .02f}, {1.1f, 0, z0 + .5f}, .48f, .016f, zinc);
            h.box({.2f, 0, z0 + .02f}, {1.3f, .4f, .05f}, dark);
        }
        for (float x : {.86f, 1.84f}) o.at(Mat4::rotation_z(kPi)).box({x, -hy, 1.15f}, {.1f, .13f, 2.2f}, timber, .006f);
        o.at(Mat4::rotation_z(kPi)).box({1.35f, -hy, 2.24f}, {1.1f, .13f, .1f}, timber, .006f);
        o.at(Mat4::rotation_z(kPi) * move(1.78f, -hy - .05f, 0) * Mat4::rotation_z(1.05f)).box({-.43f, 0, 1.15f}, {.86f, .045f, 2.02f}, machine, .005f);
        for (float sx : {-1.f, 1.f})
            for (float sy : {-1.f, 1.f}) w.box({sx * (hx + .01f), sy * (hy + .01f), eave * .5f}, {.09f, .09f, eave - .1f}, zinc);
        auto p = group("Winder foundation", pierPart).at(Vec3{winder.x + .3f, 0, 0});
        p.box({0, 0, -.28f}, {2 * hx + .36f, 2 * hy + .36f, .8f}, concrete, .02f);
        auto d = group("Winder", winderPart).at(Vec3{winder.x, 0, winder.z});
        d.at(Mat4::rotation_x(kHalfPi)).lathe({{0, -1.2f}, {1.32f, -1.2f}, {1.32f, -1.12f}, {1.04f, -1.12f}, {1.04f, -.04f}, {1.2f, -.04f}, {1.2f, .04f}, {1.04f, .04f}, {1.04f, 1.12f}, {1.32f, 1.12f}, {1.32f, 1.2f}, {0, 1.2f}}, 56, machine);
        d.rod({0, -1.7f, 0}, {0, 1.7f, 0}, .1f, bare, 18);
        for (float s : {-1.f, 1.f}) d.box({0, s * 1.55f, -.75f}, {.9f, .3f, 1.75f}, concrete, .03f);
    }

    void ground() {
        auto drop = [&](Rng& r, Vec3 p, float size) {
            float yaw = r.uniform() * kTwoPi, tip = r.range(-.8f, .8f), shade = r.range(.62f, 1.45f);
            InstanceState st;
            st.tint_scale = Vec3{shade, shade * .97f, shade * .92f};
            st.nir_scale = shade;
            clast[r.range_int(0, 5)].add(Mat4::translation(p + Z * (.2f * size)) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tip) * Mat4::scale(size), st);
        };
        auto spread = [&](Seed key, Vec3 c, Vec2 half, int count, float rafts, float biggest) {
            for (int i = 0; i < count; ++i) {
                Rng r(key.child("i", i));
                float x = c.x + r.normal(0, .5f) * half.x, y = c.y + r.normal(0, .5f) * half.y;
                float u = r.uniform(), yaw = r.uniform() * kTwoPi, pick = r.uniform();
                bool house = std::abs(x) < 3.7f && std::abs(y) < 3.7f;
                bool hoist = std::abs(x - winder.x - .3f) < 2.9f && std::abs(y) < 2.7f;
                if (house || hoist || x < -10.2f || x > 22.6f || std::abs(y) > 6.2f) continue;
                if (pick < rafts) {
                    float tone = r.range(.75f, 1.35f);
                    InstanceState st;
                    st.tint_scale = Vec3{tone, tone * .98f, tone * .94f};
                    raftFine[r.range_int(0, 4)].add(move(x, y, 0) * Mat4::rotation_z(yaw), st);
                } else
                    drop(r, {x, y, 0}, .02f + biggest * std::pow(u, 4.f));
            }
        };
        spread(seed.child("bin"), {binX, 0, 0}, {2.3f, 3.4f}, 2300, .4f, .24f);
        spread(seed.child("yard"), {5, 1, 0}, {13, 6}, 2600, .22f, .12f);
        for (float s : {-1.f, 1.f}) spread(seed.child("pier", s > 0), {3.6f + deck * .43f, s * 2.75f, 0}, {1.7f, 1.5f}, 420, .3f, .1f);

        for (int i = 0; i < 340; ++i) {
            Rng r(seed.child("weed", i));
            float t = r.uniform(), gust = r.range(.02f, .3f), size = r.range(.12f, .46f);
            int spot = r.range_int(0, 5);
            Vec3 p;
            if (spot < 2) p = {lerpf(-3.8f, 3.8f, t), (spot ? 1.f : -1.f) * (3.78f + gust), 0};
            else if (spot == 2) p = {3.78f + gust, lerpf(-3.8f, 3.8f, t), 0};
            else if (spot == 3) p = {winder.x + lerpf(-2.7f, 3.2f, t), (t < .5f ? 1.f : -1.f) * (2.72f + gust), 0};
            else p = {3.6f + deck * .43f + std::cos(t * 40) * (1.25f + gust), (spot == 4 ? 2.75f : -2.75f) + std::sin(t * 40) * (1 + gust), 0};
            if (p.y > 3 && std::abs(p.x) < 1.9f) continue;
            if (r.chance(env.burn_severity)) continue;
            bool live = r.chance(.25f + .6f * env.moisture);
            auto& c = live ? green : dry;
            int blades = r.range_int(9, 26);
            for (int k = 0; k < blades; ++k) {
                Vec2 d = r.disk();
                float h = size * r.range(.5f, 1.2f), width = r.range(.0012f, .003f), tone = r.range(-.8f, .8f);
                Vec3 root = p + Vec3{d.x, d.y, 0} * .05f - Z * .02f, lean = Vec3{d.x, d.y, 0} * (h * .55f);
                c.add_strand({root, root + lean * .3f + Z * (h * .6f), root + lean + Z * (h * .92f)}, {width, width * .8f, .0002f}, tone);
            }
        }
        for (auto* c : {&green, &dry}) {
            c->name = "Volunteer weeds";
            c->part = weedPart;
            c->material = mat_id(c == &green ? B::LiveGrass : B::DryGrass);
            if (!c->empty()) asset.curves.push_back(std::move(*c));
        }
    }
    CurveSet green{}, dry{};

    void build() {
        Prototype dome;
        dome.name = "Rivet head";
        Weld h{&dome.meshes.emplace_back(), framePart};
        h.lathe({{.019f, 0}, {.018f, .006f}, {.012f, .012f}, {0, .0145f}}, 10, iron);
        rivets = stock(std::move(dome));
        tiles = stock(grating_tile());
        for (int i = 0; i < 5; ++i) {
            raftFine[i] = stock(raft(seed.child("fine", i), .27f, 34, .012f, .05f, ore, orePart));
            raftCoarse[i] = stock(raft(seed.child("coarse", i), .27f, 20, .05f, .15f, ore, orePart));
        }
        for (int i = 0; i < 6; ++i) {
            Prototype p;
            p.name = "Muck block";
            p.meshes.push_back(chip(seed.child("clast", i), 1, 1, ore, orePart));
            clast[i] = stock(std::move(p));
        }
        tower();
        backlegs();
        sheaves();
        platforms();
        hoist();
        collar_house();
        ore_bin();
        winder_house();
        ground();
        place(rivets);
        place(tiles);
        for (auto& g : raftFine) place(g);
        for (auto& g : raftCoarse) place(g);
        for (auto& g : clast) place(g);
        assemble();
        AttrBakeOptions bake;
        bake.ao_radius = .8f;
        geom_ops::populate_surface_attrs(asset, bake);
        for (auto& p : asset.prototypes)
            for (auto& m : p.meshes)
                for (auto& a : m.attrs) a.height_above_ground = 1;
        for (auto& m : asset.meshes) {
            bool sheet = m.default_part == wallPart || m.default_part == roofPart || m.name == "Ore bin siding" || m.default_part == openPart;
            soil(m, {.175f, .15f, .115f}, .2f, sheet ? .16f : .3f, .34f, sheet ? 1.05f : .7f, sheet ? Vec3{1.7f, 1.7f, .34f} : Vec3{1, 1, .5f});
        }

        CutoutVolume pad;
        pad.center = {6.7f, 0, 0};
        pad.half_extents = {17.5f, 7.5f, 1};
        pad.blend_width = 5;
        pad.surface_material = mat_id(B::GravelRoad);
        asset.cutouts.push_back(pad);
        auto& t = asset.terrain_hint;
        t.patch_radius = 42;
        t.ground_material = mat_id(B::GravelRoad);
        t.accent_material = mat_id(B::GravelRoad);
        t.accent_radius = 16;
        t.relief_amplitude = .55f;
        t.slope_deg = 1.2f;
        t.grass_density = .3f * (1 - env.burn_severity);
        t.preferred_camera_dist = 1.7f * deck;
        t.preferred_target_z = .55f * deck;
        asset.estimated_mass_kg = 246000 * (deck / 21.6f);
        seal();
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "mining_headframe_hoist_tower";
    asset.category = "structure.mining";
    Headframe{{asset, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("mining_headframe_hoist_tower", "structure.mining",
                    "Riveted steel A-frame headframe with twin spoked sheaves, winder, collar house and ore bin",
                    generate)
