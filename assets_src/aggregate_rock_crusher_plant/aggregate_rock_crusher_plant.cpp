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

struct Plant : Yard {
    Vec3 shift = Rng(seed.child("grain")).unit_sphere() * 29;
    float stockpile = clampf(params.get_float("discharge_piles", 1), 0, 1.6f);

    PartId framePart = asset.register_part("I-beam skid and columns", "structure.frame");
    PartId hopperPart = asset.register_part("Feed hopper and grizzly", "structure.hopper");
    PartId jawPart = asset.register_part("Jaw crusher", "structure.machinery");
    PartId screenPart = asset.register_part("Triple deck vibrating screen", "structure.machinery");
    PartId clothPart = asset.register_part("Woven screen cloth", "structure.machinery");
    PartId conePart = asset.register_part("Cone crusher", "structure.machinery");
    PartId chutePart = asset.register_part("Transfer chutes", "structure.conveyor");
    PartId deckPart = asset.register_part("Catwalks and stairs", "structure.platform");
    PartId drivePart = asset.register_part("Electric drives and guards", "structure.machinery");
    PartId powerPart = asset.register_part("Generator enclosure", "structure.energy");
    PartId cablePart = asset.register_part("Conduit and spray hoses", "structure.cable");
    PartId pierPart = asset.register_part("Bearing pads", "structure.foundation");
    PartId rockPart = asset.register_part("Feed rock and crushed product", "geology.talus");
    PartId apronPart = asset.register_part("Dusty crushed rock apron", "ground.gravel");

    MaterialId paint = finish("quarry_green_enamel",
                              clamp(Vec3{params.get_float("paint_r", .014f), params.get_float("paint_g", .082f),
                                         params.get_float("paint_b", .046f)},
                                    0, .8f),
                              .13f, .46f);
    MaterialId iron = finish("cast_machine_gray", {.074f, .079f, .08f}, .1f, .56f);
    MaterialId orange = finish("flywheel_orange", {.36f, .068f, .012f}, .36f, .47f);
    MaterialId safety = finish("handrail_yellow", {.62f, .31f, .014f}, .55f, .46f);
    MaterialId ivory = finish("genset_ivory", {.44f, .425f, .36f}, .46f, .48f);
    MaterialId zinc = finish("grating_zinc", {.23f, .245f, .25f}, .21f, .5f, .74f, B::GalvanizedSteel);
    MaterialId bare = finish("abraded_steel", {.27f, .265f, .255f}, .25f, .38f, .8f, B::GalvanizedSteel);
    MaterialId rubber = mineral("lagging_rubber", {.024f, .023f, .022f}, .036f, 24);
    MaterialId dark = mat_id(B::DarkInterior);
    MaterialId concrete = mineral("scuffed_concrete", {.2f, .187f, .16f}, .235f, 31);
    MaterialId stone = mineral("crushed_quarry_stone", {.128f, .125f, .119f}, .155f, 46);
    MaterialId fines = mineral("stone_screenings", {.122f, .117f, .107f}, .15f, 34);
    InstanceGroup bolts{}, tiles{}, cloth{}, springs{};
    std::array<InstanceGroup, 5> fine{}, coarse{};
    std::array<InstanceGroup, 7> block{};

    MaterialId mineral(const char* name, Vec3 rgb, float nir, float scale) {
        auto m = asset.custom_materials.get(mat_id(B::SierraGranite));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.bump_scale = scale;
        m.micro_detail = MicroDetailType::LimeMortar;
        m.roughness = .91f;
        m.weathering_tint = rgb * Vec3{.62f, .56f, .47f};
        return asset.custom_materials.register_material(m);
    }
    void bolt(const Weld& w, Vec3 p, Vec3 n, float size = 1) {
        auto f = Basis::from_normal(n);
        InstanceState st;
        st.part_override = w.part;
        bolts.add(w.frame * Mat4::from_basis(f.tangent, f.bitangent, f.normal, p) * Mat4::scale(size), st);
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
    void stair(const Weld& w, Vec3 low, Vec3 high, float width) {
        // Runs along X. Low and high are the nosing centres at each end.
        Vec3 side = Y * (width * .5f);
        for (float s : {-1.f, 1.f}) {
            w.channel(low + side * s - Z * .1f, high + side * s - Z * .1f, .22f, .06f, s, paint);
            Vec3 a = low + side * s, b = high + side * s;
            for (float h : {.95f, .5f}) w.rod(a + Z * h, b + Z * h, .021f, safety, 10);
            int posts = std::max(2, int(length(b - a) / 1.1f));
            for (int k = 0; k <= posts; ++k) {
                Vec3 q = lerp(a, b, float(k) / posts);
                w.rod(q - Z * .1f, q + Z * .95f, .021f, safety, 10);
            }
        }
        int n = int(std::round((high.z - low.z) / .2f));
        for (int k = 1; k < n; ++k) {
            Vec3 p = lerp(low, high, float(k) / n);
            tiles.add(w.frame * Mat4::translation(p) * Mat4::scale({.52f, width * 1.94f, 1}));
            w.box(p + Vec3{high.x > low.x ? -.13f : .13f, 0, -.012f}, {.012f, width - .02f, .045f}, safety);
        }
    }
    // Totally enclosed motor on feet, shaft along local +Y.
    void motor(const Weld& w, float r, float len) const {
        auto a = w.at(Mat4::rotation_x(-kHalfPi));
        a.lathe({{0, -len * .5f}, {r * .78f, -len * .5f}, {r * .96f, -len * .44f}, {r * .96f, -len * .26f}, {r * .86f, -len * .25f},
                 {r * .86f, len * .36f}, {r, len * .37f}, {r, len * .44f}, {r * .5f, len * .5f}, {0, len * .5f}},
                24, iron);
        for (int i = 0; i < 26; ++i) {
            float t = kTwoPi * i / 26;
            Vec3 d{std::cos(t), std::sin(t), 0};
            a.at(Mat4::from_basis(d, {-d.y, d.x, 0}, Z, d * (r * .92f))).box({0, 0, len * .05f}, {r * .16f, .005f, len * .58f}, iron);
        }
        a.rod({0, 0, len * .5f}, {0, 0, len * .78f}, r * .16f, bare, 12);
        w.box({0, 0, r * 1.05f}, {r * .8f, len * .3f, r * .42f}, iron, .01f);
        for (float s : {-1.f, 1.f}) w.box({s * r * .72f, 0, -r * .94f}, {r * .42f, len * .5f, .03f}, iron);
    }
    // Pressed guard enclosing two sheaves in the local XZ plane.
    void belt_guard(const Weld& w, Vec3 a, Vec3 b, float ra, float rb, float depth) const {
        Vec3 u = normalize(b - a), v{-u.z, 0, u.x};
        std::vector<Vec2> hull;
        for (int k = 0; k <= 10; ++k) {
            float t = kHalfPi + kPi * k / 10;
            Vec3 p = a + (u * std::cos(t) + v * std::sin(t)) * ra;
            hull.push_back({p.x, p.z});
        }
        for (int k = 0; k <= 10; ++k) {
            float t = -kHalfPi + kPi * k / 10;
            Vec3 p = b + (u * std::cos(t) + v * std::sin(t)) * rb;
            hull.push_back({p.x, p.z});
        }
        float area = 0;
        for (size_t i = 0; i < hull.size(); ++i) {
            Vec2 p = hull[i], q = hull[(i + 1) % hull.size()];
            area += p.x * q.y - q.x * p.y;
        }
        if (area < 0) std::reverse(hull.begin(), hull.end());
        w.at(Mat4::translation({0, a.y, 0}) * Mat4::from_basis(X, Z, -Y, {})).plate(hull, depth, safety);
    }

    void skid() {
        auto w = group("Skid frame", framePart);
        for (float s : {-1.f, 1.f}) {
            float y = s * 1.3f;
            w.wide_flange({-7.7f, y, .42f}, {7.75f, y, .42f}, .5f, .24f, paint);
            for (float x = -7.2f; x < 7.6f; x += .9f) w.box({x, y + s * .055f, .42f}, {.014f, .1f, .44f}, paint);
            // Skid runners turn up for dragging.
            w.sheet({7.75f, y - .12f, .17f}, {8.1f, y - .12f, .42f}, {8.1f, y + .12f, .42f}, {7.75f, y + .12f, .17f}, .02f, paint);
            for (float x : {-7.1f, -4.75f}) column(w, {x, y, .67f}, {x, y * 1.02f, 4.86f}, .26f);
            for (float x : {-4.2f, -2.1f}) column(w, {x, s * 1.02f, .67f}, {x, s * 1.02f, 3.34f}, .24f);
            for (float x : {-1.05f, 2.95f}) column(w, {x, y, .67f}, {x, y, x < 0 ? 1.72f : .98f}, .2f);
            for (float z : {2.45f, 4.72f}) w.wide_flange({-7.1f, y, z}, {-4.75f, y, z}, .2f, .16f, paint);
            w.angle({-7.1f, y, .8f}, {-4.75f, y, 2.35f}, .1f, paint);
            w.angle({-4.75f, y, .8f}, {-7.1f, y, 2.35f}, .1f, paint);
            w.angle({-7.1f, y, 2.56f}, {-4.75f, y, 4.6f}, .1f, paint);
            w.angle({-4.75f, y, 2.56f}, {-7.1f, y, 4.6f}, .1f, paint);
            w.wide_flange({-4.6f, s * 1.02f, 3.44f}, {-1.55f, s * 1.02f, 3.44f}, .24f, .18f, paint);
            w.angle({-4.2f, s * 1.06f, .8f}, {-2.1f, s * 1.06f, 3.25f}, .09f, paint);
        }
        for (float x : {-7.55f, -5.9f, -4.2f, -2.1f, -.1f, 1.6f, 3.2f, 4.7f, 6.4f, 7.6f}) w.wide_flange({x, -1.3f, .4f}, {x, 1.3f, .4f}, .36f, .16f, paint);
        for (float x : {-7.1f, -4.75f}) {
            w.wide_flange({x, -1.32f, 4.72f}, {x, 1.32f, 4.72f}, .2f, .16f, paint);
            w.angle({x, -1.3f, 2.5f}, {x, 1.3f, 4.6f}, .09f, paint);
            w.wide_flange({x, -1.32f, 2.45f}, {x, 1.32f, 2.45f}, .16f, .12f, paint);
        }
        for (float x : {-4.2f, -2.1f}) w.wide_flange({x, -1.02f, 3.42f}, {x, 1.02f, 3.42f}, .2f, .16f, paint);
        auto p = group("Bearing pads", pierPart);
        for (float x : {-7.1f, -4.6f, -2.1f, .8f, 3.6f, 6.8f}) p.box({x, 0, -.21f}, {.8f, 3.5f, .76f}, concrete, .02f);
    }
    void column(const Weld& w, Vec3 a, Vec3 b, float size) {
        w.wide_flange(a, b, size, size * .92f, paint, X);
        for (Vec3 p : {a, b}) {
            float s = p.z == a.z ? 1 : -1;
            w.box(p + Z * (s * .012f), {size * 1.6f, size * 1.6f, .024f}, paint, .003f);
            for (float u : {-1.f, 1.f})
                for (float v : {-1.f, 1.f}) bolt(w, p + Vec3{u * size * .62f, v * size * .62f, s * .024f}, Z * s);
        }
    }

    void feed() {
        auto w = group("Feed hopper", hopperPart);
        using Ring = std::array<Vec3, 4>;
        auto ring = [](float x0, float x1, float y, float z0, float z1) {
            return Ring{{{x0, -y, z0}, {x1, -y, z1}, {x1, y, z1}, {x0, y, z0}}};
        };
        Ring lo = ring(-7.15f, -4.55f, .56f, 5.06f, 4.9f), hi = ring(-7.95f, -4.05f, 1.72f, 6.12f, 6.0f), rim = ring(-8, -4, 1.75f, 6.42f, 6.26f);
        for (int i = 0; i < 4; ++i) {
            int j = (i + 1) % 4;
            w.sheet(lo[i], lo[j], hi[j], hi[i], .014f, paint, .024f);
            w.sheet(hi[i], hi[j], rim[j], rim[i], .014f, paint, .014f);
            w.wide_flange(hi[i], hi[j], .13f, .12f, paint);
            w.bar(rim[i], rim[j], .12f, .07f, paint);
            Vec3 out = normalize(cross(lo[j] - lo[i], hi[i] - lo[i]));
            int n = i % 2 ? 5 : 7;
            for (int k = 0; k <= n; ++k) {
                float t = lerpf(.03f, .97f, float(k) / n);
                w.bar(lerp(lo[i], lo[j], t) + out * .05f, lerp(hi[i], hi[j], t) + out * .05f, .014f, .1f, paint, out);
            }
        }
        // Tapered manganese bars pitch toward the crusher so oversize sheds off.
        for (int i = 0; i < 12; ++i) {
            float y = -1.54f + .28f * i;
            auto g = w.at(along({-7.98f, y, 6.5f}, {-3.98f, y, 6.18f}));
            Mesh bar = geom_ops::make_box({2, .035f, .08f}, bare, hopperPart, 1);
            for (auto& p : bar.positions) p.y *= p.z > 0 ? 1.25f : .7f;
            geom_ops::compute_normals(bar);
            g.add(bar, move(2, 0, .02f));
        }
        for (float x : {-7.9f, -6.6f, -5.3f, -4.08f}) w.rod({x, -1.7f, 6.4f - (x + 7.98f) * .08f}, {x, 1.7f, 6.4f - (x + 7.98f) * .08f}, .035f, bare, 12);

        // Vibrating pan feeder under the throat.
        auto f = w.at(along({-7.2f, 0, 4.86f}, {-3.55f, 0, 4.66f}));
        float len = 3.66f;
        f.box({len * .5f, 0, 0}, {len, 1.22f, .03f}, bare);
        for (float s : {-1.f, 1.f}) {
            f.box({len * .5f, s * .63f, .16f}, {len, .03f, .56f}, orange, .006f);
            for (float x = .3f; x < len; x += .48f) f.box({x, s * .665f, .14f}, {.05f, .05f, .5f}, orange);
            for (float x : {.35f, 2.5f}) springs.add(w.frame * move(-7.2f + x, s * .86f, 4.55f - .055f * x) * Mat4::scale({1, 1, .85f}));
            for (float x : {.35f, 2.5f}) f.box({x, s * .8f, .05f}, {.26f, .3f, .05f}, orange, .005f);
        }
        f.box({.75f, 0, -.2f}, {.55f, .9f, .32f}, orange, .03f);
        motor(w.at(Vec3{-6.6f, -1.62f, 4.42f}) , .15f, .46f);
        w.box({-6.6f, -1.52f, 4.25f}, {.5f, .7f, .04f}, paint);
    }

    void jaw() {
        auto w = group("Jaw crusher body", jawPart);
        std::array<Vec2, 7> cheek{{{-3.92f, 3.58f}, {-2.35f, 3.58f}, {-1.78f, 4.1f}, {-1.72f, 4.82f}, {-2.02f, 5.24f}, {-2.6f, 5.3f}, {-3.92f, 5.3f}}};
        for (float s : {-1.f, 1.f}) {
            w.at(Mat4::translation({0, s * .64f, 0}) * Mat4::from_basis(X, Z, -Y, {})).plate(cheek, .09f, iron);
            // Cast stiffeners cross each side frame.
            for (float z : {3.7f, 4.22f, 4.74f, 5.2f}) w.box({-3.05f, s * .74f, z}, {1.7f - (z > 5 ? .3f : 0), .12f, .055f}, iron, .008f);
            for (float x : {-3.86f, -3.3f, -2.72f}) w.box({x, s * .73f, 4.44f}, {.055f, .1f, 1.62f}, iron, .008f);
            for (float x : {-3.6f, -3.0f, -2.45f}) bolt(w, {x, s * .8f, 3.7f}, Y * s, 1.5f);

            auto h = w.at(Mat4::translation({-2.2f, s * 1.0f, 4.78f}) * Mat4::rotation_x(-s * kHalfPi));
            h.lathe({{0, -.14f}, {.17f, -.14f}, {.17f, -.05f}, {.5f, -.05f}, {.52f, -.13f}, {.72f, -.13f}, {.74f, -.11f}, {.74f, .11f}, {.72f, .13f},
                     {.52f, .13f}, {.5f, .05f}, {.17f, .05f}, {.17f, .15f}, {.1f, .17f}, {0, .17f}},
                    56, orange);
            for (int k = 0; k < 5; ++k) {
                float a = kTwoPi * k / 5 + .3f;
                h.rod({.34f * std::cos(a), .34f * std::sin(a), -.056f}, {.34f * std::cos(a), .34f * std::sin(a), .056f}, .095f, dark, 20);
            }
            w.box({-2.2f, s * .8f, 4.78f}, {.52f, .16f, .5f}, iron, .05f);
        }
        w.rod({-2.2f, -1.1f, 4.78f}, {-2.2f, 1.1f, 4.78f}, .1f, bare, 18);
        w.sheet({-3.93f, .64f, 3.6f}, {-3.93f, -.64f, 3.6f}, {-3.93f, -.64f, 4.62f}, {-3.93f, .64f, 4.62f}, .1f, iron);
        w.sheet({-1.76f, -.62f, 4.1f}, {-1.76f, .62f, 4.1f}, {-1.72f, .62f, 4.82f}, {-1.72f, -.62f, 4.82f}, .06f, iron);
        // Fixed and swing jaw liners pinch down to the closed side setting.
        for (int i = 0; i < 9; ++i) {
            float y = -.52f + .13f * i;
            w.bar({-3.78f, y, 5.2f}, {-3.36f, y, 3.62f}, .07f, .1f, bare, X);
            w.bar({-2.55f, y, 5.26f}, {-3.12f, y, 3.62f}, .07f, .1f, bare, X);
        }
        w.sheet({-2.72f, -.6f, 5.28f}, {-1.98f, -.6f, 5.26f}, {-1.98f, .6f, 5.26f}, {-2.72f, .6f, 5.28f}, .07f, iron);
        w.box({-1.62f, 0, 4.2f}, {.2f, .5f, .34f}, orange, .02f);
        w.rod({-1.95f, .22f, 3.86f}, {-1.12f, .22f, 3.74f}, .032f, bare, 12);
        // Feed box with a chain curtain.
        auto c = group("Crusher feed box", chutePart);
        for (float s : {-1.f, 1.f}) {
            Vec3 a{-3.98f, s * .72f, 4.95f}, b{-2.5f, s * .72f, 5.28f}, d{-3.98f, s * .72f, 5.72f}, e{-2.5f, s * .72f, 5.72f};
            if (s < 0) c.sheet(a, b, e, d, .012f, paint);
            else c.sheet(b, a, d, e, .012f, paint);
        }
        c.sheet({-2.5f, -.72f, 5.28f}, {-2.5f, .72f, 5.28f}, {-2.5f, .72f, 5.72f}, {-2.5f, -.72f, 5.72f}, .012f, paint);
        c.bar({-3.98f, .72f, 5.73f}, {-2.5f, .72f, 5.73f}, .06f, .06f, paint);
        c.bar({-3.98f, -.72f, 5.73f}, {-2.5f, -.72f, 5.73f}, .06f, .06f, paint);

        auto d = group("Crusher drive", drivePart);
        motor(d.at(Vec3{-.72f, -1.42f, 3.98f}), .25f, .78f);
        d.box({-.72f, -1.42f, 3.71f}, {.8f, .8f, .07f}, paint, .006f);
        belt_guard(d, {-2.2f, -1.28f, 4.78f}, {-.72f, -1.28f, 3.98f}, .42f, .24f, .2f);

        // Undersize drops through a lined chute onto the screen feed box.
        c.sheet({-3.75f, -.6f, 3.22f}, {-1.05f, -.6f, 2.78f}, {-1.05f, .6f, 2.78f}, {-3.75f, .6f, 3.22f}, .016f, paint);
        for (float s : {-1.f, 1.f}) {
            Vec3 a{-3.75f, s * .62f, 3.2f}, b{-1.05f, s * .62f, 2.76f}, e{-1.05f, s * .62f, 3.24f}, f{-3.75f, s * .62f, 3.58f};
            if (s < 0) c.sheet(a, b, e, f, .012f, paint);
            else c.sheet(b, a, f, e, .012f, paint);
            for (float t : {.05f, .35f, .65f, .95f}) c.angle(lerp(a, b, t) + Y * (s * .01f), lerp(f, e, t) + Y * (s * .01f), .06f, paint, X);
        }
    }

    float slope = deg_to_rad(12);
    Mat4 deckFrame = Mat4::translation({-1.25f, 0, 2.92f}) * Mat4::rotation_y(slope);
    static constexpr float deckLen = 4.55f, deckHalf = .72f;
    void screen() {
        auto w = group("Screen box", screenPart).at(deckFrame);
        // Local +X runs down the decks and the top cloth is at z = -0.24.
        std::array<Vec2, 6> side{{{0, -1.16f}, {deckLen, -1.16f}, {deckLen, -.18f}, {deckLen - .3f, .02f}, {.12f, .12f}, {0, .04f}}};
        for (float s : {-1.f, 1.f}) {
            w.at(Mat4::translation({0, s * (deckHalf + .02f), 0}) * Mat4::from_basis(X, Z, -Y, {})).plate(side, .016f, paint);
            for (float x = .3f; x < deckLen; x += .46f) w.angle({x, s * (deckHalf + .03f), -1.12f}, {x, s * (deckHalf + .03f), .02f}, .065f, paint, X);
            for (float z : {-1.12f, -.86f, -.52f, -.2f}) w.angle({.04f, s * (deckHalf + .03f), z}, {deckLen - .04f, s * (deckHalf + .03f), z}, .055f, paint);
            for (float x = .1f; x < deckLen; x += .23f)
                for (float z : {-.88f, -.54f, -.22f}) bolt(w, {x, s * (deckHalf + .034f), z + .03f}, Y * s, .8f);
            // Coil springs carry the live frame off the skid columns.
            for (float x : {.22f, 4.28f}) {
                w.box({x, s * (deckHalf + .27f), -.72f}, {.34f, .46f, .05f}, paint, .006f);
                w.box({x, s * (deckHalf + .06f), -.6f}, {.3f, .06f, .3f}, paint, .006f);
                Vec3 p = deckFrame.transform_point({x, s * (deckHalf + .33f), -.75f});
                for (float e : {-.09f, .09f}) springs.add(Mat4::translation({p.x + e, p.y, p.z - .33f}));
            }
        }
        for (int d = 0; d < 3; ++d) {
            float z = -.24f - .33f * d;
            for (float x = .1f; x < deckLen; x += .55f) w.rod({x, -deckHalf, z - .07f}, {x, deckHalf, z - .07f}, .035f, paint, 10);
            if (d) w.box({deckLen * .5f, 0, z - .03f}, {deckLen, 2 * deckHalf, .012f}, d == 2 ? fines : bare);
            int nx = 9, ny = 3;
            for (int j = 0; d < 2 && j < ny; ++j)
                for (int i = 0; i < nx; ++i)
                    cloth.add(deckFrame * move((i + .5f) * deckLen / nx, (j - 1) * .48f, z) * Mat4::scale({deckLen / nx * 2, .96f, 1}));
            for (float s : {-1.f, 1.f}) w.box({deckLen * .5f, s * (deckHalf - .04f), z + .03f}, {deckLen, .06f, .05f}, rubber, .008f);
        }
        // The exciter shaft tube crosses the box at its centre of mass.
        w.rod({2.1f, -deckHalf - .12f, -.4f}, {2.1f, deckHalf + .12f, -.4f}, .15f, iron, 24);
        for (float s : {-1.f, 1.f}) w.at(Mat4::translation({2.1f, s * (deckHalf + .1f), -.4f}) * Mat4::rotation_x(-s * kHalfPi)).lathe({{0, -.05f}, {.27f, -.05f}, {.27f, .02f}, {.2f, .07f}, {.12f, .13f}, {0, .13f}}, 32, orange);
        auto d = group("Screen drive", drivePart);
        Vec3 shaft = deckFrame.transform_point({2.1f, 0, -.4f});
        belt_guard(d, {shaft.x, 1.06f, shaft.z}, {shaft.x + .98f, 1.06f, 1.42f}, .27f, .17f, .16f);
        motor(d.at(Mat4::translation({shaft.x + .98f, 1.42f, 1.42f}) * Mat4::rotation_z(kPi)), .16f, .52f);
        d.box({shaft.x + .98f, 1.4f, 1.24f}, {.55f, .62f, .04f}, paint);
        for (float e : {-.2f, .2f}) d.angle({shaft.x + .98f + e, 1.35f, .66f}, {shaft.x + .98f + e, 1.35f, 1.22f}, .07f, paint, X);
        // Spray bar knocks down dust over the feed end.
        w.rod({.35f, -deckHalf - .1f, .42f}, {.35f, deckHalf + .1f, .42f}, .024f, bare, 10);
        for (float s : {-1.f, 1.f}) w.rod({.35f, s * (deckHalf + .08f), .42f}, {.35f, s * (deckHalf + .04f), -.1f}, .02f, bare, 8);
        for (float y = -.6f; y < .7f; y += .3f) w.cone({.35f, y, .42f}, {.35f, y, .32f}, .012f, .026f, orange, 8);

        for (int i = 0; i < 330; ++i) {
            Rng r(seed.child("deck", i));
            float x = deckLen * std::pow(r.uniform(), 1.25f), y = r.range(-.52f, .52f), yaw = r.uniform() * kTwoPi, tone = r.range(.7f, 1.25f), size = r.range(.5f, .85f);
            InstanceState st;
            st.tint_scale = Vec3(tone);
            if (r.chance(.25f + .55f * x / deckLen))
                block[r.range_int(0, 6)].add(deckFrame * move(x, y, -.2f) * Mat4::rotation_z(yaw) * Mat4::scale(.06f + .1f * size * size), st);
            else
                coarse[r.range_int(0, 4)].add(deckFrame * move(x, y * .75f, -.235f) * Mat4::rotation_z(yaw) * Mat4::scale({size, size, 1}), st);
        }
    }
    struct Heap {
        float x, y, h;
    };
    std::array<Heap, 3> heaps{{{.35f, 3.05f, .98f}, {2.45f, 3.2f, .82f}, {6.35f, -2.75f, .95f}}};
    void chutes() {
        auto w = group("Discharge chutes", chutePart);
        // Undersize hoppers beneath the bottom deck.
        Vec3 a = deckFrame.transform_point({0, 0, -1.18f}), b = deckFrame.transform_point({deckLen, 0, -1.18f});
        for (int k = 0; k < 2; ++k) {
            float x0 = lerpf(a.x, b.x, k * .5f), x1 = lerpf(a.x, b.x, .5f + k * .5f);
            float z0 = lerpf(a.z, b.z, k * .5f), z1 = lerpf(a.z, b.z, .5f + k * .5f), cx = heaps[k].x, low = k ? .78f : .92f;
            Vec3 p0{x0, -.7f, z0}, p1{x1, -.7f, z1}, p2{x1, .7f, z1}, p3{x0, .7f, z0};
            Vec3 q0{cx - .3f, -.3f, low}, q1{cx + .3f, -.3f, low}, q2{cx + .3f, .66f, low}, q3{cx - .3f, .66f, low};
            w.sheet(q0, q1, p1, p0, .01f, paint, .01f);
            w.sheet(q1, q2, p2, p1, .01f, paint, .01f);
            w.sheet(q2, q3, p3, p2, .01f, paint, .01f);
            w.sheet(q3, q0, p0, p3, .01f, paint, .01f);
            // Trough spout beneath the catwalk throws clear of the skid.
            Vec3 s0{cx, .5f, low + .16f}, s1{cx, 2.42f, low - .06f + .16f};
            for (float s : {-1.f, 1.f}) {
                Vec3 e = X * (s * .34f);
                Vec3 u0 = s0 + e, u1 = s1 + e;
                if (s > 0) w.sheet(u0 - Z * .16f, u1 - Z * .16f, u1 + Z * .2f, u0 + Z * .2f, .01f, paint);
                else w.sheet(u1 - Z * .16f, u0 - Z * .16f, u0 + Z * .2f, u1 + Z * .2f, .01f, paint);
                w.angle(u0 + Z * .2f, u1 + Z * .2f, .05f, paint);
            }
            w.sheet(s0 + Vec3{-.34f, 0, -.16f}, s0 + Vec3{.34f, 0, -.16f}, s1 + Vec3{.34f, 0, -.16f}, s1 + Vec3{-.34f, 0, -.16f}, .012f, bare);
            w.sheet(s1 + Vec3{.34f, .02f, -.42f}, s1 + Vec3{-.34f, .02f, -.42f}, s1 + Vec3{-.34f, 0, .2f}, s1 + Vec3{.34f, 0, .2f}, .012f, rubber, .03f);
            for (int i = 0; i < 26; ++i) {
                Rng r(seed.child("spout", k).child(i));
                Vec3 p = lerp(s0, s1, r.uniform()) + X * r.range(-.14f, .14f) - Z * .13f;
                float yaw = r.uniform() * kTwoPi;
                (k ? coarse : fine)[r.range_int(0, 4)].add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale(.75f));
            }
        }
        // Oversize lip carries the top deck into the cone.
        Vec3 l = deckFrame.transform_point({deckLen, 0, -.25f});
        w.sheet({l.x - .05f, -.68f, l.z}, {4.62f, -.42f, 1.72f}, {4.62f, .42f, 1.72f}, {l.x - .05f, .68f, l.z}, .014f, bare);
        for (float s : {-1.f, 1.f}) {
            Vec3 a0{l.x - .05f, s * .69f, l.z - .04f}, b0{4.62f, s * .43f, 1.68f};
            if (s < 0) w.sheet(a0, b0, b0 + Z * .34f, a0 + Z * .4f, .012f, paint);
            else w.sheet(b0, a0, a0 + Z * .4f, b0 + Z * .34f, .012f, paint);
        }
        w.angle({l.x + .1f, -.75f, .66f}, {l.x + .1f, -.75f, l.z - .1f}, .07f, paint, X);
        w.angle({l.x + .1f, .75f, .66f}, {l.x + .1f, .75f, l.z - .1f}, .07f, paint, X);
        // Cone product returns through a side spout.
        Vec3 c0{5.05f, -.5f, .8f}, c1{heaps[2].x - .15f, -2.2f, .92f};
        w.bar(c0 + Z * .02f, c1 + Z * .12f, .52f, .03f, paint);
        for (float s : {-1.f, 1.f}) {
            Vec3 e = normalize(cross(Z, c1 - c0)) * (s * .27f);
            w.bar(c0 + e + Z * .14f, c1 + e + Z * .24f, .012f, .3f, paint);
        }
    }

    void cone() {
        auto w = group("Cone crusher body", conePart).at(Vec3{5.12f, 0, .6f});
        w.lathe({{0, 0}, {.74f, 0}, {.74f, .06f}, {.6f, .07f}, {.57f, .42f}, {.66f, .5f}, {.8f, .52f}, {.8f, .66f}, {.7f, .68f}, {.7f, .78f}, {.76f, .8f},
                 {.76f, .96f}, {.66f, 1.0f}, {.5f, 1.04f}, {.5f, 1.02f}, {.36f, .8f}, {0, .84f}},
                48, iron);
        for (int i = 0; i < 36; ++i) {
            float a = kTwoPi * i / 36;
            w.at(Mat4::rotation_z(a) * move(.775f, 0, .88f)).box({}, {.05f, .06f, .13f}, orange, .006f);
        }
        for (int i = 0; i < 12; ++i) {
            float a = kTwoPi * i / 12;
            Vec3 d{std::cos(a), std::sin(a), 0};
            w.rod(d * .74f + Z * .3f, d * .74f + Z * .72f, .045f, bare, 12);
            bolt(w, d * .67f + Z * .06f, Z, 1.6f);
        }
        w.lathe({{.4f, .98f}, {.66f, 1.24f}, {.68f, 1.24f}, {.44f, .98f}}, 40, orange);
        w.lathe({{.0f, .92f}, {.2f, .9f}, {.12f, 1.0f}, {0, 1.03f}}, 24, bare);
        w.box({0, .72f, .27f}, {.42f, .7f, .36f}, iron, .04f);
        auto d = group("Cone drive", drivePart);
        belt_guard(d, {5.12f, 1.22f, .9f}, {5.12f + .02f, 1.22f, 1.62f}, .34f, .24f, .22f);
    }
    void generator() {
        auto w = group("Generator set", powerPart).at(Vec3{6.95f, 0, .68f});
        w.box({0, 0, .06f}, {1.52f, 2.62f, .12f}, iron, .01f);
        w.box({0, 0, 1.0f}, {1.44f, 2.54f, 1.72f}, ivory, .035f);
        w.box({0, 0, 1.9f}, {1.52f, 2.62f, .06f}, ivory, .018f);
        for (float s : {-1.f, 1.f}) {
            for (float y : {-.78f, .02f, .82f}) {
                w.box({s * .725f, y, .98f}, {.012f, .74f, 1.46f}, ivory, .005f);
                w.box({s * .738f, y + .3f, .98f}, {.02f, .035f, .16f}, iron, .004f);
                for (float z : {.5f, 1.46f}) w.rod({s * .735f, y - .36f, z - .06f}, {s * .735f, y - .36f, z + .06f}, .014f, iron, 8);
            }
            for (int k = 0; k < 13; ++k)
                w.at(Mat4::translation({s * .738f, -.8f, .42f + .06f * k}) * Mat4::rotation_y(s * .5f)).box({}, {.03f, .52f, .006f}, iron);
            w.box({0, s * 1.278f, 1.05f}, {1.0f, .02f, 1.1f}, dark);
            for (int k = 0; k < 15; ++k) w.at(Mat4::translation({0, s * 1.29f, .56f + .07f * k}) * Mat4::rotation_x(-s * .55f)).box({}, {1.02f, .055f, .006f}, ivory);
        }
        w.rod({.32f, .62f, 1.9f}, {.32f, .62f, 2.12f}, .16f, iron, 24);
        w.rod({.32f, .3f, 2.18f}, {.32f, .94f, 2.18f}, .13f, iron, 24);
        w.rod({.32f, .94f, 2.18f}, {.32f, 1.08f, 2.18f}, .05f, iron, 14);
        w.rod({.32f, 1.07f, 2.16f}, {.32f, 1.1f, 2.5f}, .05f, iron, 14);
        w.at(Vec3{-.28f, -.5f, 1.93f}).lathe({{.44f, 0}, {.46f, .1f}, {.42f, .1f}, {.42f, .03f}, {0, .03f}}, 36, iron);
        for (int k = 0; k < 8; ++k) {
            float a = kPi * k / 8;
            Vec3 d{std::cos(a) * .43f, std::sin(a) * .43f, 0};
            w.rod(Vec3{-.28f, -.5f, 2.025f} - d, Vec3{-.28f, -.5f, 2.025f} + d, .006f, zinc, 6);
        }
        for (float x : {-.6f, .6f})
            for (float y : {-1.15f, 1.15f}) w.rod({x, y, 1.92f}, {x, y, 2.02f}, .03f, orange, 10);
        // Motor control cabinet on the screen side.
        auto c = group("Motor control cabinet", powerPart);
        c.box({6.0f, -.95f, 1.55f}, {.34f, .82f, 1.5f}, iron, .012f);
        for (float y : {-1.15f, -.75f}) {
            c.box({5.825f, y, 1.58f}, {.012f, .37f, 1.36f}, iron, .004f);
            c.box({5.81f, y + .13f, 1.6f}, {.02f, .02f, .12f}, bare);
        }
    }

    void access() {
        auto w = group("Catwalks", deckPart);
        constexpr float cat = 2.0f, upper = 3.6f;
        auto beam = [&](Vec3 a, Vec3 b) { w.channel(a - Z * .09f, b - Z * .09f, .16f, .06f, a.y > 0 ? -1.f : 1.f, paint); };
        for (float s : {-1.f, 1.f}) {
            float y0 = s * 1.62f, y1 = s * 2.5f;
            floor(w, {-1.35f, std::min(y0, y1)}, {4.2f, std::max(y0, y1)}, cat);
            beam({-1.35f, y0, cat}, {4.2f, y0, cat});
            beam({-1.35f, y1, cat}, {4.2f, y1, cat});
            for (float x : {-1.3f, .1f, 1.45f, 2.8f, 4.15f}) {
                w.channel({x, s * 1.3f, cat - .24f}, {x, y1, cat - .24f}, .14f, .05f, 1, paint);
                w.angle({x, s * 1.42f, .7f}, {x, s * 1.42f, cat - .2f}, .09f, paint, X);
                w.angle({x, s * 1.44f, cat - 1.0f}, {x, y1 - .1f * s, cat - .3f}, .07f, paint);
            }
        }
        guard(w, {{-.45f, 1.62f, cat}, {.5f, 1.62f, cat}});
        guard(w, {{-1.35f, 2.5f, cat}, {4.2f, 2.5f, cat}});
        guard(w, {{-1.35f, -1.62f, cat}, {-1.35f, -2.5f, cat}, {4.2f, -2.5f, cat}, {4.2f, -1.62f, cat}});
        stair(w, {6.75f, 2.06f, .06f}, {4.2f, 2.06f, cat}, .8f);

        // Upper service deck wraps the crusher inlet.
        floor(w, {-4.55f, 1.18f}, {-2.75f, 2.5f}, upper);
        floor(w, {-4.55f, -2.5f}, {-.15f, -1.75f}, upper);
        floor(w, {-4.55f, -1.75f}, {-2.75f, -1.18f}, upper);
        beam({-4.55f, 2.5f, upper}, {-2.75f, 2.5f, upper});
        beam({-4.55f, 1.2f, upper}, {-2.75f, 1.2f, upper});
        beam({-4.55f, -2.5f, upper}, {-.15f, -2.5f, upper});
        w.channel({-.15f, -2.5f, upper - .09f}, {-.15f, -1.0f, upper - .09f}, .16f, .06f, 1, paint);
        w.wide_flange({-1.6f, -1.05f, upper - .09f}, {-.15f, -1.05f, upper - .09f}, .18f, .14f, paint);
        w.wide_flange({-.35f, -1.3f, .67f}, {-.35f, -1.3f, upper - .18f}, .16f, .14f, paint, X);
        for (float x : {-4.5f, -3.6f, -2.8f})
            for (float s : {-1.f, 1.f}) {
                w.channel({x, s * 1.0f, upper - .1f}, {x, s * 2.5f, upper - .1f}, .14f, .05f, 1, paint);
                w.angle({x, s * 1.1f, upper - 1.25f}, {x, s * 2.4f, upper - .2f}, .08f, paint);
            }
        guard(w, {{-2.75f, 1.2f, upper}, {-2.75f, 1.58f, upper}});
        guard(w, {{-2.75f, 2.5f, upper}, {-4.55f, 2.5f, upper}, {-4.55f, 1.4f, upper}});
        guard(w, {{-4.55f, -1.4f, upper}, {-4.55f, -2.5f, upper}, {-.15f, -2.5f, upper}, {-.15f, -1.0f, upper}});
        stair(w, {-1.1f, 2.04f, cat}, {-2.75f, 2.04f, upper}, .8f);
    }

    void hoses() {
        auto& c = asset.curves.emplace_back();
        c.name = "Cables";
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = rubber;
        c.part = cablePart;
        auto run = [&](std::vector<Vec3> knots, float r, float sag) {
            std::vector<Vec3> p;
            for (size_t i = 0; i + 1 < knots.size(); ++i)
                for (int k = 0; k < 8; ++k) {
                    float t = k / 8.f;
                    p.push_back(lerp(knots[i], knots[i + 1], t) - Z * (sag * 4 * t * (1 - t)));
                }
            p.push_back(knots.back());
            c.add_strand(p, std::vector<float>(p.size(), r));
        };
        run({{6.0f, -.95f, 2.3f}, {5.6f, -1.52f, 1.92f}, {2, -1.5f, 1.85f}, {-1.2f, -1.5f, 1.85f}, {-1.5f, -1.3f, 3.2f}, {-.72f, -1.42f, 4.24f}}, .021f, .03f);
        run({{6.0f, -.8f, 2.3f}, {5.4f, -1.48f, 1.96f}, {0, -1.48f, 1.9f}, {-4.6f, -1.36f, 2.6f}, {-6.6f, -1.62f, 4.6f}}, .017f, .04f);
        run({{6.0f, -.7f, .9f}, {4.2f, 1.28f, .72f}, {2.2f, 1.36f, .72f}, {1.78f, 1.42f, 1.6f}}, .017f, .02f);
        run({{-1.9f, .85f, 3.2f}, {-1.35f, .84f, 3.0f}, {-.86f, .84f, 3.24f}}, .015f, .05f);
        run({{5.2f, -1.2f, .03f}, {4.4f, -2.7f, .05f}, {2.2f, -3.2f, .05f}, {-.6f, -2.9f, .05f}, {-3.3f, -3.3f, .05f}}, .024f, -.0f);
    }

    float terrain(float x, float y) const {
        Vec3 p{x, y, 0};
        float z = .03f + .022f * fbm(p * .7f + shift, 3) + .01f * gradient_noise(p * 4 + shift);
        // Spillage banks up along the skid and below the hopper.
        float skid = std::exp(-std::pow((std::abs(y) - 1.35f) / .42f, 2.f)) * smoothstep(8, 6.5f, std::abs(x));
        z += skid * (.1f + .1f * gradient_noise(p * 1.7f + shift));
        z += .34f * std::exp(-(std::pow((x + 5.4f) / 1.1f, 2.f) + std::pow(y / .8f, 2.f)));
        for (auto& h : heaps) {
            float d = std::hypot(x - h.x, y - h.y) + .12f * gradient_noise(p * 1.1f + shift);
            float bearing = std::atan2(y - h.y, x - h.x);
            float cone = h.h * stockpile - .72f * (std::hypot(d, .16f) - .1f) + .04f * gradient_noise(Vec3{std::cos(bearing) * 4, std::sin(bearing) * 4, d});
            float k = .16f, t = saturate(.5f + .5f * (cone - z) / k);
            z = lerpf(z, cone, t) + k * t * (1 - t);
        }
        return z;
    }
    float edge(Vec3 p) const {
        float dx = std::max(0.f, std::abs(p.x) - 7.2f), dy = std::max(0.f, std::abs(p.y - .1f) - 2.9f);
        return 1.75f + .6f * fbm(p * .7f + shift, 3) + .2f * gradient_noise(p * 2.3f) - std::hypot(dx, dy);
    }
    void apron() {
        Mesh& m = *group("Rock apron", apronPart).mesh;
        m.default_material = fines;
        constexpr float hx = 9.7f, hy = 5.4f;
        constexpr int nx = 260, ny = 146;
        std::vector<int64_t> slot;
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                Vec3 p{(2.f * i / nx - 1) * hx, (2.f * j / ny - 1) * hy, 0};
                float rim = edge(p);
                slot.push_back(rim > -.3f ? int64_t(m.positions.size()) : -1);
                if (rim <= -.3f) continue;
                p.z = terrain(p.x, p.y) - .1f * smoothstep(1.1f, -.25f, rim);
                float mound = smoothstep(.1f, .4f, p.z), patch = fbm(p * .9f + shift, 3);
                Vec3 dust = Vec3{.132f, .121f, .102f} * (1 + .42f * patch + .2f * gradient_noise(p * 4));
                Vec3 rgb = lerp(dust, Vec3{.122f, .118f, .109f} * (1 + .3f * patch), mound);
                rgb = lerp(Vec3{.185f, .162f, .134f}, rgb, smoothstep(.05f, 1.2f, rim));
                // Gear oil weeps beneath the crusher bearings.
                float oil = smoothstep(.75f, .1f, std::hypot(p.x - 5.1f, (p.y - 1.9f) * 1.3f) + .5f * patch) * wear * (1 - mound);
                rgb = lerp(rgb, {.03f, .026f, .022f}, .75f * oil);
                m.positions.push_back(p);
                m.uvs.push_back({p.x, p.y});
                SurfaceAttrs a;
                a.moisture = env.moisture * (.15f + .3f * std::max(0.f, patch));
                m.attrs.push_back(a);
                m.vertex_albedo.emplace_back(rgb, 1.22f * rgb.x);
            }
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                int k = j * (nx + 1) + i;
                auto a = slot[k], b = slot[k + 1], d = slot[k + nx + 1], c = slot[k + nx + 2];
                if (std::min({a, b, c, d}) < 0) continue;
                for (auto v : {a, b, c, a, c, d}) m.indices.push_back(uint32_t(v));
            }
        geom_ops::compute_tangents(m);
        auto sites = geom_ops::poisson_disk(seed.child("rafts"), {-hx, -hy}, {hx, hy}, .16f);
        for (size_t i = 0; i < sites.size(); ++i) {
            Rng r(seed.child("raft", i));
            Vec3 p{sites[i].x, sites[i].y, 0};
            p.z = terrain(p.x, p.y);
            float keep = r.uniform(), yaw = r.uniform() * kTwoPi, tone = r.range(.8f, 1.2f), pick = r.uniform();
            if (edge(p) < .25f || keep > .4f + .6f * gradient_noise(p * .9f + shift) + .8f * smoothstep(.07f, .25f, p.z)) continue;
            constexpr float e = .08f;
            auto f = Basis::from_normal({terrain(p.x - e, p.y) - terrain(p.x + e, p.y), terrain(p.x, p.y - e) - terrain(p.x, p.y + e), 2 * e});
            InstanceState st;
            st.tint_scale = Vec3{tone, tone * .99f, tone * .965f};
            st.nir_scale = tone;
            // Each spout drops its own grade.
            float grade = std::hypot(p.x - heaps[0].x, p.y - heaps[0].y) < 1.6f ? .04f : .5f;
            (pick < grade ? coarse : fine)[r.range_int(0, 4)].add(Mat4::from_basis(f.tangent, f.bitangent, f.normal, p) * Mat4::rotation_z(yaw), st);
        }
        for (int i = 0; i < 700; ++i) {
            Rng r(seed.child("stray", i));
            Vec3 p{r.range(-hx, hx), r.normal(0, 2.6f), 0};
            float size = .04f + .2f * std::pow(r.uniform(), 6.f), yaw = r.uniform() * kTwoPi, tip = r.range(-1.f, 1.f), tone = r.range(.7f, 1.25f);
            if (edge(p) < .1f) continue;
            InstanceState st;
            st.tint_scale = Vec3{tone, tone * .985f, tone * .955f};
            p.z = terrain(p.x, p.y) + .2f * size;
            block[r.range_int(0, 6)].add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tip) * Mat4::scale(size), st);
        }
    }
    // Run-of-mine rock chokes the throat and hangs on the grizzly.
    void charge() {
        auto level = [&](float x, float y) {
            float wall = std::max(std::abs(x + 6) / 1.9f, std::abs(y) / 1.68f);
            return 5.55f + .46f * std::pow(wall, 1.4f) + .1f * gradient_noise(Vec3{x, y, 0} * 1.4f + shift);
        };
        Mesh m;
        m.default_material = fines;
        m.default_part = rockPart;
        constexpr int nx = 32, ny = 28;
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                float x = -6 + (2.f * i / nx - 1) * 1.86f, y = (2.f * j / ny - 1) * 1.66f;
                m.positions.push_back({x, y, std::min(level(x, y), 6.02f)});
                if (i == nx || j == ny) continue;
                uint32_t a = j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        group("Hopper charge", rockPart).add(m);
        for (int i = 0; i < 620; ++i) {
            Rng r(seed.child("rom", i));
            float x = -6 + r.range(-1.6f, 1.6f), y = r.range(-1.4f, 1.4f), size = .09f + .24f * std::pow(r.uniform(), 2.4f);
            float yaw = r.uniform() * kTwoPi, tip = r.range(-1.4f, 1.4f), tone = r.range(.65f, 1.3f);
            InstanceState st;
            st.tint_scale = Vec3{tone, tone * .985f, tone * .95f};
            block[r.range_int(0, 6)].add(move(x, y, level(x, y) + .12f * size) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tip) * Mat4::scale(size), st);
        }
        for (int i = 0; i < 9; ++i) {
            Rng r(seed.child("oversize", i));
            float x = r.range(-7.2f, -4.6f), y = r.range(-1.3f, 1.3f), size = r.range(.34f, .58f), yaw = r.uniform() * kTwoPi, tone = r.range(.8f, 1.2f);
            InstanceState st;
            st.tint_scale = Vec3{tone, tone * .985f, tone * .95f};
            block[r.range_int(0, 6)].add(move(x, y, 6.6f - (x + 7.98f) * .08f + .2f * size) * Mat4::rotation_z(yaw) * Mat4::rotation_y(.08f) * Mat4::scale(size), st);
        }
        for (int i = 0; i < 46; ++i) {
            Rng r(seed.child("jaw", i));
            float x = r.range(-3.7f, -2.7f), y = r.range(-.5f, .5f), size = r.range(.14f, .34f), yaw = r.uniform() * kTwoPi, tip = r.range(-1.f, 1.f);
            block[r.range_int(0, 6)].add(move(x, y, 4.9f + r.range(-.2f, .24f)) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tip) * Mat4::scale(size));
        }
    }

    void build() {
        Prototype hex;
        hex.name = "Structural bolt";
        Weld h{&hex.meshes.emplace_back(), framePart};
        h.rod({0, 0, -.002f}, {0, 0, .004f}, .02f, bare, 12);
        h.rod({0, 0, .004f}, {0, 0, .017f}, .015f, bare, 6);
        bolts = stock(std::move(hex));
        tiles = stock(grating_tile());
        Prototype mesh;
        mesh.name = "Woven wire cloth";
        Weld k{&mesh.meshes.emplace_back(), clothPart};
        for (int i = 0; i < 9; ++i) {
            float u = -.222f + .0555f * i;
            k.rod({-.25f, u, .003f}, {.25f, u, .003f}, .0055f, bare, 5);
            k.rod({u, -.25f, -.003f}, {u, .25f, -.003f}, .0055f, bare, 5);
        }
        cloth = stock(std::move(mesh));
        Prototype coil;
        coil.name = "Isolation spring";
        std::vector<SweepKnot> helix;
        for (int i = 0; i <= 60; ++i) {
            float a = kTwoPi * i / 12;
            helix.push_back({{.068f * std::cos(a), .068f * std::sin(a), .012f + .3f * i / 60}, Vec2{1}});
        }
        std::array<Vec2, 7> wire;
        for (int i = 0; i < 7; ++i) wire[i] = {.0125f * std::cos(kTwoPi * i / 7), .0125f * std::sin(kTwoPi * i / 7)};
        SweepOptions so;
        so.steps_per_span = 1;
        so.cap_ends = true;
        so.material = orange;
        so.part = screenPart;
        coil.meshes.push_back(geom_ops::sweep_profile(wire, helix, so));
        springs = stock(std::move(coil));
        for (int i = 0; i < 5; ++i) {
            fine[i] = stock(raft(seed.child("fine", i), .22f, 44, .01f, .036f, stone, rockPart));
            coarse[i] = stock(raft(seed.child("coarse", i), .24f, 26, .03f, .085f, stone, rockPart));
        }
        for (int i = 0; i < 7; ++i) {
            Prototype p;
            p.name = "Blast rock";
            p.meshes.push_back(chip(seed.child("block", i), 1, 2, stone, rockPart));
            block[i] = stock(std::move(p));
        }
        skid();
        feed();
        jaw();
        screen();
        chutes();
        cone();
        generator();
        access();
        hoses();
        charge();
        apron();
        for (auto* g : {&bolts, &tiles, &cloth, &springs}) place(*g);
        for (auto& g : fine) place(g);
        for (auto& g : coarse) place(g);
        for (auto& g : block) place(g);
        assemble();
        AttrBakeOptions bake;
        bake.ao_radius = .7f;
        geom_ops::populate_surface_attrs(asset, bake);
        for (auto& p : asset.prototypes)
            for (auto& m : p.meshes)
                for (auto& a : m.attrs) a.height_above_ground = 1;
        for (auto& m : asset.meshes) soil(m, {.2f, .182f, .15f}, .22f, 1.05f, .85f, .6f, {1, 1, .6f});

        CutoutVolume pad;
        pad.half_extents = {9, 4.6f, 1};
        pad.blend_width = 4;
        pad.surface_material = mat_id(B::GravelRoad);
        asset.cutouts.push_back(pad);
        auto& t = asset.terrain_hint;
        t.patch_radius = 30;
        t.ground_material = t.accent_material = mat_id(B::GravelRoad);
        t.accent_radius = 10;
        t.relief_amplitude = .38f;
        t.slope_deg = 1;
        t.grass_density = .1f * (1 - env.burn_severity);
        t.preferred_camera_dist = 22;
        t.preferred_target_z = 2.7f;
        asset.estimated_mass_kg = 68500;
        seal();
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "aggregate_rock_crusher_plant";
    asset.category = "structure.mining";
    Plant{{asset, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("aggregate_rock_crusher_plant", "structure.mining",
                    "Skid mounted jaw and cone crusher plant with grizzly hopper, triple deck screen and catwalks",
                    generate)
