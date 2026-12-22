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
    // Toes point along local +Y when lean is positive.
    void channel(Vec3 a, Vec3 b, float h, float w, float lean, MaterialId mat, Vec3 up = Z) const {
        auto s = at(along(a, b, up));
        float l = length(b - a), t = .045f * h + .003f;
        s.box({l * .5f, 0, 0}, {l, t, h}, mat);
        for (float e : {-1.f, 1.f}) s.box({l * .5f, lean * w * .5f, e * (h - t) * .5f}, {l, w, t}, mat);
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

struct Portal : Yard {
    float grade = .85f; // Track bench above the natural ground
    float rise = clampf(params.get_float("cliff_height", 7.2f), 5.2f, 13);
    float half = clampf(params.get_float("width", 15.4f) * .5f, 5.5f, 14);
    float drift = 7.1f; // Lined length of the heading
    float gauge = .61f, clear = 1.02f, tall = 2.12f;
    Vec3 shift = Rng(seed.child("grain")).unit_sphere() * 33;

    PartId rockPart = asset.register_part("Fractured cliff face", "geology.bedrock");
    PartId talusPart = asset.register_part("Rockfall blocks", "geology.boulder");
    PartId dumpPart = asset.register_part("Waste rock dump", "geology.talus");
    PartId driftPart = asset.register_part("Rock drift", "structure.tunnel");
    PartId setPart = asset.register_part("Square timber sets", "structure.portal");
    PartId lagPart = asset.register_part("Lagging boards", "structure.lagging");
    PartId shedPart = asset.register_part("Corrugated snowshed", "structure.canopy");
    PartId railPart = asset.register_part("Narrow gauge rails", "transport.rail");
    PartId tiePart = asset.register_part("Hewn ties", "transport.tie");
    PartId carPart = asset.register_part("Ore car", "vehicle.rail");
    PartId pipePart = asset.register_part("Compressed air line", "structure.pipe");
    PartId grassPart = asset.register_part("Bunchgrass", "vegetation.grass");

    Vec3 rock = clamp(Vec3{params.get_float("rock_r", .165f), params.get_float("rock_g", .132f), params.get_float("rock_b", .102f)}, .02f, .7f);
    MaterialId stone = mineral("iron_stained_country_rock", rock, 1.35f * rock.x, 24);
    MaterialId waste = mineral("mine_waste_rock", rock * Vec3{.96f, .93f, .9f}, 1.3f * rock.x, 46);
    MaterialId earth = mineral("thin_hill_soil", {.094f, .066f, .04f}, .15f, 42, MicroDetailType::SoilGravel);
    MaterialId fir = timber("squared_douglas_fir", {.122f, .08f, .047f}, .24f);
    MaterialId board = timber("rough_sawn_lagging", {.15f, .108f, .071f}, .27f);
    MaterialId creosote = timber("creosoted_tie", {.052f, .037f, .026f}, .1f);
    MaterialId rust = finish("scaled_rail_rust", {.112f, .043f, .02f}, .165f, .82f, .12f, B::RustedSteel);
    MaterialId polish = finish("worn_rail_head", {.24f, .21f, .185f}, .24f, .4f, .75f, B::GalvanizedSteel);
    MaterialId sheetIron = finish("rusted_corrugated", {.2f, .185f, .17f}, .21f, .66f, .3f, B::GalvanizedSteel);
    MaterialId dark = mat_id(B::DarkInterior);
    std::array<InstanceGroup, 5> fine{}, coarse{};
    std::array<InstanceGroup, 8> block{};
    std::array<InstanceGroup, 10> joint{};
    InstanceGroup spikes{};
    std::array<InstanceGroup, 6> tuft{};

    MaterialId mineral(const char* name, Vec3 rgb, float nir, float scale, MicroDetailType detail = MicroDetailType::LimeMortar) {
        auto m = asset.custom_materials.get(mat_id(B::SierraGranite));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.bump_scale = scale;
        m.bump_strength = 1.1f;
        m.micro_detail = detail;
        m.roughness = .92f;
        m.weathering_tint = rgb * Vec3{.55f, .5f, .43f};
        return asset.custom_materials.register_material(m);
    }
    MaterialId timber(const char* name, Vec3 rgb, float nir) {
        auto m = asset.custom_materials.get(mat_id(B::WeatheredTimber));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.weathering_tint = rgb * .5f + Vec3{.012f, .012f, .012f};
        return asset.custom_materials.register_material(m);
    }

    // Joint blocks from a jittered lattice. Every cell owns a cleavage plane.
    struct Facet {
        float height, seam, tone;
    };
    Facet cleave(Vec3 p, Vec3 size, float relief, float tilt, Seed key) const {
        // Beds dip gently out of the hill, the master joints lean across them.
        Vec3 q{p.x + .22f * p.z, p.y - .16f * p.z, p.z + .17f * p.x - .1f * p.y};
        q = q / size;
        Vec3 base{std::floor(q.x), std::floor(q.y), std::floor(q.z)};
        float d1 = 1e9f, d2 = 1e9f;
        Facet a{}, b{};
        for (int k = -1; k <= 1; ++k)
            for (int j = -1; j <= 1; ++j)
                for (int i = -1; i <= 1; ++i) {
                    Vec3 c = base + Vec3{float(i), float(j), float(k)};
                    uint64_t id = uint64_t(int64_t(c.x) + 512) << 40 | uint64_t(int64_t(c.y) + 512) << 20 | uint64_t(int64_t(c.z) + 512);
                    Rng r(key.child(id));
                    float jx = r.range(.12f, .88f), jy = r.range(.12f, .88f), jz = r.range(.12f, .88f);
                    Vec3 v = q - c - Vec3{jx, jy, jz};
                    // A blocky metric keeps the joints straight.
                    float d = .55f * length(v) + .45f * std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
                    if (d >= d2) continue;
                    float h = r.range(-1.f, 1.f), tx = r.range(-1.f, 1.f), ty = r.range(-1.f, 1.f), tz = r.range(-1.f, .35f), tone = r.range(-1.f, 1.f);
                    Facet f{relief * h + tilt * dot(v * size, Vec3{tx, ty, tz}), 0, tone};
                    if (d < d1) {
                        d2 = d1, b = a;
                        d1 = d, a = f;
                    } else
                        d2 = d, b = f;
                }
        float t = .5f * smoothstep(.03f, 0, d2 - d1);
        return {lerpf(a.height, b.height, t), smoothstep(.075f, .01f, d2 - d1), lerpf(a.tone, b.tone, t)};
    }
    Vec3 hillside(float x, float s) const {
        // (y, z) section from the toe over the brow to a concave rear foot.
        constexpr int n = 9;
        std::array<Vec2, n> k{{{.7f, -.75f}, {.25f, .6f}, {-.1f, 2.6f}, {-.5f, .72f * rise}, {-1.15f, .97f * rise}, {-3.1f, rise + .1f}, {-6.6f, .72f * rise}, {-10.3f, .21f * rise}, {-14, -.6f}}};
        constexpr std::array<float, n> at{0, .1f, .26f, .46f, .56f, .66f, .8f, .92f, 1};
        int i = 0;
        while (i + 2 < n && s > at[i + 1]) ++i;
        float t = (s - at[i]) / (at[i + 1] - at[i]);
        Vec2 a = k[std::max(i - 1, 0)], b = k[i], c = k[i + 1], d = k[std::min(i + 2, n - 1)];
        Vec2 p = .5f * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * (t * t) + (3 * b - a - 3 * c + d) * (t * t * t));
        float side = std::abs(x) / half;
        Vec3 q = Vec3{x, p.x, 0} + shift;
        float rag = (.13f * gradient_noise(q * .19f) + .035f * gradient_noise(q * .8f)) * smoothstep(1, .75f, side);
        float stand = (1 - smoothstep(.2f, 1, side + rag)) * (1 - .17f * x / half);
        stand = std::max(0.f, stand * (1 + .1f * gradient_noise(q * .37f + Z * 5) * smoothstep(1.5f, 3.5f, std::abs(x))));
        float z = p.y * stand - .75f * (1 - stand);
        float y = (p.x < 0 ? p.x * lerpf(.62f, 1, stand) : p.x) - 1.3f * side * side;
        return {x, y, z};
    }
    struct Outcrop {
        Vec3 p, n;
        float seam, tone;
    };
    Outcrop cliff(float x, float s) const {
        constexpr float e = .004f;
        Vec3 p = hillside(x, s);
        Vec3 n = normalize(cross(hillside(x, std::min(1.f, s + e)) - hillside(x, std::max(0.f, s - e)), hillside(x + .02f, s) - hillside(x - .02f, s)));
        Vec3 q = p + shift;
        Facet f = cleave(q, {.95f, .9f, .6f}, .05f, .1f, seed.child("master"));
        // The joint blocks stand proud of this core. Soil smooths the rear.
        float bare = smoothstep(.74f, .56f, s);
        float move = -.36f * std::max(smoothstep(.62f, .5f, s), smoothstep(.8f, .7f, s) * smoothstep(.3f, .6f, n.y)) + .2f * (1 - .7f * bare) * fbm(q * .9f, 5) + .025f * gradient_noise(q * 7);
        return {p + n * move, n, bare * f.seam, bare * f.tone};
    }

    // Bedding and two joint sets share one frame across the whole outcrop.
    struct Joints {
        Vec3 u, v, w;
    };
    static Joints joints() {
        Vec3 w = normalize(Vec3{.17f, -.1f, 1}), u = normalize(Vec3{1, -.12f, 0} - w * dot(Vec3{1, -.12f, 0}, w));
        return {u, cross(w, u), w};
    }
    // One joint bounded block, a polytope with spalled corners.
    Mesh joint_block(Seed key) const {
        struct Plane {
            Vec3 n;
            float h, tone, iron;
        };
        Rng r(key);
        std::vector<Plane> planes;
        auto cleft = [&](Vec3 n, float lean, float h) {
            Vec3 off = r.unit_sphere() * lean;
            float tone = r.range(-1.f, 1.f), iron = r.uniform();
            planes.push_back({normalize(n + off), h, tone, iron});
        };
        for (Vec3 n : {X, Y, Z})
            for (float s : {-1.f, 1.f}) cleft(n * s, n.z > 0 ? .06f : .16f, r.range(.45f, .51f));
        for (int i = 0; i < 9; ++i) {
            Vec3 n = r.unit_sphere();
            n = normalize(Vec3{std::copysign(.5f, n.x) + .6f * n.x, std::copysign(.4f, n.y) + .7f * n.y, .9f * n.z});
            cleft(n, 0, (std::abs(n.x) + std::abs(n.y) + std::abs(n.z)) * .5f * r.range(.7f, .97f));
        }
        Mesh m;
        m.default_material = stone;
        m.default_part = rockPart;
        constexpr int n = 20;
        Vec3 off = r.unit_sphere() * 40;
        for (int face = 0; face < 6; ++face) {
            Vec3 axis = face / 2 == 0 ? X : face / 2 == 1 ? Y : Z;
            axis *= face % 2 ? 1.f : -1.f;
            Vec3 a = std::abs(axis.z) > .5f ? X : Z, b = cross(axis, a);
            uint32_t base = m.positions.size();
            for (int j = 0; j <= n; ++j)
                for (int i = 0; i <= n; ++i) {
                    Vec3 d = axis + a * (2.f * i / n - 1) + b * (2.f * j / n - 1);
                    float t = 1e9f, next = 1e9f;
                    const Plane* hit = &planes[0];
                    for (auto& q : planes) {
                        float along = dot(q.n, d);
                        if (along < 1e-3f) continue;
                        // Hackly break: each face carries shallow steps.
                        float step = .014f * std::floor(3.4f * gradient_noise(d * 1.25f + off + q.n * 5) + .3f * gradient_noise(d * 4 - off));
                        float at = (q.h + step) / along;
                        if (at < t) next = t, t = at, hit = &q;
                        else next = std::min(next, at);
                    }
                    Vec3 p = d * t;
                    float arris = smoothstep(.05f, 0, next - t);
                    p *= 1 + .016f * fbm(p * 7 + off, 4) - .025f * arris * (.5f + gradient_noise(p * 6 + off));
                    float mottled = fbm(p * 3.4f + off, 5);
                    Vec3 rgb = rock * (1 + .24f * hit->tone + .75f * mottled + .16f * arris);
                    rgb = lerp(rgb, {.176f, .09f, .04f}, smoothstep(.45f, .95f, hit->iron + .5f * mottled) * .62f);
                    rgb = lerp(rgb, rock * Vec3{.45f, .42f, .4f}, smoothstep(.08f, .36f, gradient_noise(p * 1.6f - off)) * .6f);
                    m.positions.push_back(p);
                    m.uvs.push_back({float(i) / n, float(j) / n});
                    m.attrs.push_back({});
                    m.vertex_albedo.emplace_back(rgb, 1.32f * rgb.x);
                    if (i == n || j == n) continue;
                    uint32_t k = base + j * (n + 1) + i, l = k + n + 1;
                    m.indices.insert(m.indices.end(), {k, k + 1, l + 1, k, l + 1, l});
                }
        }
        crease(m, .82f);
        return m;
    }
    InstanceState weathered(Rng& r, Vec3 p) const {
        float tone = r.range(.7f, 1.08f), warm = r.range(-.05f, .09f);
        // Runoff darkens broad vertical bands of the face.
        float varnish = smoothstep(.02f, .34f, fbm(Vec3{p.x * .5f, p.y * .5f, p.z * .12f} + shift, 3)) * (.25f + .4f * env.weathering);
        tone *= 1 - varnish;
        InstanceState st;
        st.tint_scale = Vec3{tone * (1 + warm), tone, tone * (1 - warm)};
        st.nir_scale = tone;
        return st;
    }
    void quarry_block(const Joints& f, Vec3 front, Vec3 size, Seed key) {
        Rng r(key);
        float yaw = r.range(-.07f, .07f), nod = r.range(-.05f, .05f), roll = r.range(-.045f, .045f);
        int pick = r.range_int(0, 9), turn = r.range_int(0, 1);
        Vec3 c = front - f.v * (.5f * size.y);
        auto st = weathered(r, c);
        joint[pick].add(Mat4::from_basis(f.u, f.v, f.w, c) * Mat4::rotation_z(yaw + turn * kPi) * Mat4::rotation_x(nod) * Mat4::rotation_y(roll) * Mat4::scale(size * 1.13f), st);
    }
    void ledges() {
        for (int i = 0; i < 10; ++i) {
            Prototype p;
            p.name = "Joint block";
            p.meshes.push_back(joint_block(seed.child("joint", i)));
            joint[i] = stock(std::move(p));
        }
        auto f = joints();
        float bed = -1.6f;
        for (int k = 0; bed < rise + 3; ++k) {
            Rng r(seed.child("bed", k));
            float thick = r.chance(.3f) ? r.range(.26f, .42f) : r.range(.5f, 1.05f), ledge = r.range(-.12f, .24f);
            float x = -half + r.uniform();
            for (int i = 0; x < half; ++i) {
                Seed key = seed.child("bed", k).child("joint", i);
                Rng q(key);
                float wide = thick * q.range(.75f, 2.1f), deep = q.range(1.1f, 1.7f), proud = std::max(-.08f, ledge + q.range(-.12f, .3f));
                bool split = q.chance(.38f);
                float cx = x + .5f * wide;
                x += wide;
                // Walk up the section until this bed breaks the surface.
                float mid = bed + .5f * thick, s = 0;
                Vec3 p;
                auto outcrop = [&] {
                    p = hillside(cx, s = 0);
                    while (s < .6f && dot(p, f.w) < mid) p = hillside(cx, s += .006f);
                    return s > 0 && s < .6f;
                };
                if (!outcrop()) continue;
                float top = p.z + .5f * thick, low = p.z - .5f * thick;
                // Trim blocks that would close the heading.
                constexpr float jamb = 1.62f;
                float inner = std::abs(cx) - .5f * wide, outer = std::abs(cx) + .5f * wide;
                if (inner < jamb && low < grade + tall + .56f) {
                    if (outer < jamb + .3f) continue;
                    inner = jamb;
                    wide = outer - inner;
                    cx = std::copysign(.5f * (inner + outer), cx);
                    if (!outcrop()) continue;
                }
                if (inner < 3 && low < grade + tall + .92f) proud = std::min(proud, .08f - p.y);
                if (top < -.2f) continue;
                Vec3 at = p + f.v * proud;
                if (!split) {
                    quarry_block(f, at, {wide, deep, thick}, key.child("whole"));
                    continue;
                }
                float cu = q.range(.36f, .64f), cw = q.range(.38f, .62f);
                for (int c = 0; c < 4; ++c) {
                    float su = c % 2 ? 1 - cu : cu, sw = c / 2 ? 1 - cw : cw, back = q.range(-.2f, .06f);
                    Vec3 o = f.u * (wide * (c % 2 ? .5f * cu : .5f * cu - .5f)) + f.w * (thick * (c / 2 ? .5f * cw : .5f * cw - .5f));
                    quarry_block(f, at + o + f.v * back, {wide * su, deep, thick * sw}, key.child("part", c));
                }
            }
            bed += thick;
        }
        // Ribs of the same beds break through the thin soil behind the brow.
        for (int i = 0; i < 900; ++i) {
            Seed key = seed.child("rib", i);
            Rng q(key);
            float x = q.range(-half * .86f, half * .86f), s = lerpf(.5f, .93f, std::pow(q.uniform(), 1.4f)), size = .28f + 1.05f * std::pow(q.uniform(), 1.8f), flat = q.range(.4f, .75f), sink = q.range(.0f, .3f);
            auto c = cliff(x, s);
            if (c.p.z < .15f || gradient_noise(c.p * .55f - shift) < -.04f + .4f * smoothstep(.62f, .95f, s)) continue;
            quarry_block(f, c.p + f.v * (.45f * size) - f.w * (sink * size * flat), {size * 1.3f, size * .9f, size * flat}, key.child("rib"));
        }
        // Frost shattered scree and soil crumbs over the rear slope.
        for (int i = 0; i < 5200; ++i) {
            Rng q(seed.child("mantle", i));
            float x = q.range(-half * .97f, half * .97f), s = q.range(.52f, 1), pick = q.uniform(), yaw = q.uniform() * kTwoPi;
            auto c = cliff(x, s);
            if (c.p.z < -.05f || q.uniform() > .72f + 1.2f * gradient_noise(c.p * .7f + shift)) continue;
            auto b = Basis::from_normal(c.n);
            (pick < .35f ? coarse : fine)[q.range_int(0, 4)].add(Mat4::from_basis(b.tangent, b.bitangent, b.normal, c.p) * Mat4::rotation_z(yaw), tinted(q));
        }
    }

    void bedrock() {
        Mesh& m = *group("Cliff core and hill", rockPart).mesh;
        m.default_material = stone;
        int nx = std::clamp(int(2 * half / .1f), 120, 280);
        constexpr int nt = 110, nb = 84;
        constexpr float brow = .56f;
        int ns = nt + nb;
        std::vector<uint8_t> hole;
        for (int j = 0; j <= ns; ++j)
            for (int i = 0; i <= nx; ++i) {
                float x = (2.f * i / nx - 1) * half;
                float s = j < nt ? brow * j / nt : lerpf(brow, 1, float(j - nt) / nb);
                auto c = cliff(x, s);
                Vec3 p = c.p;
                hole.push_back(s < .45f && std::abs(p.x) < 1.42f && p.z < grade + 2.75f && p.z > -.4f);
                float stain = fbm(p * .9f + shift, 4);
                Vec3 rgb = rock * (.72f + .26f * c.tone + .3f * stain) * (1 - .5f * c.seam);
                float sod = smoothstep(.52f, .62f, s + .1f * stain);
                rgb = lerp(rgb, Vec3{.098f, .069f, .043f} * (1 + .75f * stain), sod);
                m.positions.push_back(p);
                m.uvs.push_back({x, s * 20});
                m.vertex_albedo.emplace_back(rgb, 1.45f * rgb.x);
                m.attrs.push_back({});
            }
        for (int j = 0; j < ns; ++j)
            for (int i = 0; i < nx; ++i) {
                uint32_t a = j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
                if (hole[a] && hole[b] && hole[c] && hole[d]) continue;
                if ((i + j) % 2) m.indices.insert(m.indices.end(), {b, a, d, b, d, c});
                else m.indices.insert(m.indices.end(), {b, a, c, a, d, c});
                m.face_materials.insert(m.face_materials.end(), 2, j < nt ? stone : earth);
            }
        crease(m, .72f);
    }
    // Give joint edges separate normals on either side so faces stay planar.
    static void crease(Mesh& m, float limit) {
        size_t count = m.positions.size();
        std::vector<Vec3> sum(count);
        std::vector<int> next(count, -1);
        for (size_t f = 0; f < m.indices.size(); f += 3) {
            Vec3 a = m.positions[m.indices[f]], b = m.positions[m.indices[f + 1]], c = m.positions[m.indices[f + 2]];
            Vec3 n = normalize(cross(b - a, c - a));
            for (int k = 0; k < 3; ++k) {
                int v = m.indices[f + k];
                while (length_sq(sum[v]) > 0 && dot(normalize(sum[v]), n) < limit) {
                    if (next[v] < 0) {
                        next[v] = sum.size();
                        sum.push_back({});
                        next.push_back(-1);
                        m.positions.push_back(Vec3(m.positions[v]));
                        m.uvs.push_back(Vec2(m.uvs[v]));
                        m.vertex_albedo.push_back(Vec4(m.vertex_albedo[v]));
                        m.attrs.push_back(SurfaceAttrs(m.attrs[v]));
                    }
                    v = next[v];
                }
                sum[v] += n;
                m.indices[f + k] = v;
            }
        }
        for (auto& n : sum) n = normalize(n);
        m.normals = std::move(sum);
        geom_ops::compute_tangents(m);
    }
    // Barring down leaves a rough horseshoe heading behind the timber.
    void heading() {
        Mesh& m = *group("Rock drift", driftPart).mesh;
        m.default_material = stone;
        constexpr int nu = 40, nv = 90;
        for (int j = 0; j <= nv; ++j) {
            float v = float(j) / nv, y = lerpf(.12f, -drift, std::pow(v, 1.15f));
            float flare = 1 + .42f * smoothstep(.05f, -.22f, -y - .02f);
            for (int i = 0; i <= nu; ++i) {
                float a = kPi * i / nu;
                float w = (clear + .44f) * flare, h = (tall + .62f) * flare;
                // Superellipse section, springing below the ballast.
                float cx = std::cos(a), sz = std::max(0.f, std::sin(a));
                Vec3 p{std::copysign(std::pow(std::abs(cx), .55f), cx) * w, y, grade - .5f + std::pow(sz, .55f) * (h + .5f)};
                Facet f = cleave(p + shift, {.62f, .7f, .5f}, .09f, .35f, seed.child("drift"));
                Vec3 out = normalize(Vec3{cx, 0, sz});
                p += out * (f.height + .05f * fbm(p * 3 + shift, 3));
                float fade = std::exp(-std::max(0.f, -y) / 5);
                Vec3 rgb = rock * (1 + .3f * f.tone) * (1 - .4f * f.seam) * (.35f + .6f * fade);
                m.positions.push_back(p);
                m.uvs.push_back({a, y});
                m.vertex_albedo.emplace_back(rgb, 1.3f * rgb.x);
                if (i == nu || j == nv) continue;
                uint32_t k = j * (nu + 1) + i, up = k + nu + 1;
                m.indices.insert(m.indices.end(), {k, k + 1, up + 1, k, up + 1, up});
            }
        }
        geom_ops::compute_tangents(m);
        auto w = group("Heading face", driftPart);
        w.box({0, -drift - .04f, grade + 1.2f}, {4.2f, .1f, 4.2f}, dark);
    }

    // Squared timbers with a slightly wavy adzed face.
    void baulk(const Weld& w, Vec3 a, Vec3 b, float t, float h, MaterialId mat, Seed key, Vec3 up = Z) const {
        Rng r(key);
        float tone = r.range(-.75f, .65f), twist = r.range(-.02f, .02f), bow = r.range(-.008f, .008f);
        float l = length(b - a);
        int n = std::max(3, int(l / .22f));
        Mesh m;
        m.default_material = mat;
        m.default_part = w.part;
        Vec3 off = Vec3{r.uniform() * 9, 0, 0} + shift;
        constexpr float chamfer = .07f;
        std::array<Vec2, 8> ring{{{.5f, -.5f + chamfer}, {.5f, .5f - chamfer}, {.5f - chamfer, .5f}, {-.5f + chamfer, .5f}, {-.5f, .5f - chamfer}, {-.5f, -.5f + chamfer}, {-.5f + chamfer, -.5f}, {.5f - chamfer, -.5f}}};
        for (int k = 0; k < 8; ++k) {
            uint32_t base = m.positions.size();
            for (int j = 0; j <= n; ++j)
                for (int e = 0; e < 2; ++e) {
                    Vec2 q = ring[(k + e) % 8];
                    float x = l * j / n, ang = twist * (float(j) / n - .5f);
                    float dy = (q.x * std::cos(ang) - q.y * std::sin(ang)) * t, dz = (q.x * std::sin(ang) + q.y * std::cos(ang)) * h;
                    float adze = .0045f * gradient_noise(Vec3{x * 5, q.x * 3, q.y * 3} + off);
                    m.positions.push_back({x, dy + adze + bow * std::sin(kPi * j / n), dz + adze});
                    m.uvs.push_back({x, float(e)});
                }
            for (int j = 0; j < n; ++j) {
                uint32_t v = base + 2 * j;
                m.indices.insert(m.indices.end(), {v, v + 2, v + 3, v, v + 3, v + 1});
            }
        }
        for (float s : {0.f, 1.f}) {
            uint32_t base = m.positions.size();
            for (auto q : ring) {
                m.positions.push_back({s * l, q.x * t, q.y * h});
                m.uvs.push_back(q);
            }
            for (uint32_t k = 1; k + 1 < 8; ++k)
                if (s > 0) m.indices.insert(m.indices.end(), {base, base + k, base + k + 1});
                else m.indices.insert(m.indices.end(), {base, base + k + 1, base + k});
        }
        w.add(m, along(a, b, up), tone);
    }
    Vec3 post(float s, float z) const { return {s * lerpf(clear + .17f, clear + .02f, (z - grade) / tall), 0, z}; }
    void timbering() {
        auto w = group("Timber sets", setPart);
        auto lag = group("Lagging", lagPart);
        std::array<float, 9> stations{2.42f, 1.38f, .36f, -.75f, -1.9f, -3.05f, -4.2f, -5.35f, -6.5f};
        for (size_t i = 0; i < stations.size(); ++i) {
            float y = stations[i], stout = i == 2 ? .34f : .27f;
            Seed key = seed.child("set", i);
            Rng r(key);
            float settle = r.range(0, .035f), lean = r.range(-.03f, .03f);
            for (float s : {-1.f, 1.f}) {
                Vec3 lo = post(s, grade - .35f) + Y * y, hi = post(s, grade + tall) + Y * (y + lean);
                hi.z -= s > 0 ? settle : 0;
                baulk(w, lo, hi, stout, stout, fir, key.child("post", s > 0), Y);
                // Wedges tighten the cap against the ground.
                baulk(w, hi + Vec3{-s * .16f, 0, .31f}, hi + Vec3{s * .22f, 0, .35f}, .13f, .06f, board, key.child("wedge", s > 0));
                // Knee braces stiffen the free standing sets.
                if (i < 2) baulk(w, post(s, grade + 1.45f) + Y * y, Vec3{s * .42f, y + lean, grade + tall + .02f}, .14f, .14f, fir, key.child("knee", s > 0), Y);
            }
            float cap = i == 2 ? 1.82f : 1.5f;
            Vec3 a{-cap, y + lean, grade + tall + .15f}, b{cap, y + lean, grade + tall + .15f - settle};
            baulk(w, a, b, stout, stout * 1.06f, fir, key.child("cap"));
            if (i > 1) baulk(w, {-clear - .1f, y, grade - .2f}, {clear + .1f, y, grade - .2f}, .22f, .2f, creosote, key.child("sill"));
            // Iron dogs pin post to cap.
            for (float s : {-1.f, 1.f}) w.bar(post(s, grade + tall - .2f) + Y * (y + stout * .5f + .012f), Vec3{s * (clear + .05f), y + lean + stout * .5f + .012f, grade + tall + .22f}, .016f, .035f, rust, X);
            if (i + 1 == stations.size()) continue;
            float next = stations[i + 1];
            bool covered = i >= 2;
            // Side and back lagging bears on the outside of the sets.
            for (float s : {-1.f, 1.f})
                for (int k = 0; k < 9; ++k) {
                    Rng q(key.child("side", k + (s > 0 ? 20 : 0)));
                    float width = q.range(.17f, .235f), over = q.range(.02f, .16f), jog = q.range(-.012f, .012f), gone = q.uniform();
                    if (!covered && (i == 0 ? k > 2 : k > 4)) continue;
                    if (gone < .05f + .12f * env.age * (covered ? .5f : 1)) continue;
                    float z = grade + .1f + .235f * k;
                    Vec3 p = post(s, z) + Vec3{s * (stout * .5f + .035f + jog), 0, 0};
                    baulk(lag, {p.x, y + over, z}, {p.x, next - over, z + jog}, .045f, width, board, key.child("plank", k + (s > 0 ? 20 : 0)));
                }
            for (int k = 0; covered && k < 13; ++k) {
                Rng q(key.child("roof", k));
                float width = q.range(.17f, .225f), over = q.range(.02f, .15f), jog = q.range(-.01f, .014f);
                float x = -1.36f + .227f * k;
                baulk(lag, {x, y + over, grade + tall + .33f + jog}, {x + jog, next - over, grade + tall + .33f - jog}, width, .05f, board, key.child("cover", k));
            }
        }
        // Heavy header and wing cribbing retain the loose collar.
        baulk(w, {-2.2f, .4f, grade + tall + .49f}, {2.24f, .42f, grade + tall + .47f}, .32f, .3f, fir, seed.child("header"));
        baulk(w, {-1.98f, .27f, grade + tall + .79f}, {2.02f, .25f, grade + tall + .8f}, .29f, .28f, fir, seed.child("header", 1));
        for (float s : {-1.f, 1.f})
            for (int k = 0; k < 8; ++k) {
                Seed key = seed.child("crib", k + (s > 0 ? 30 : 0));
                Rng r(key);
                float z = grade - .32f + .285f * k, reach = 2.75f - .13f * k + r.range(-.12f, .14f), rot = r.range(-.012f, .012f);
                baulk(w, {s * (clear + .42f), .47f - .025f * k, z}, {s * reach, .3f - .03f * k, z + rot}, .24f, .265f, fir, key.child("log"));
            }
    }

    void snowshed() {
        auto w = group("Snowshed framing", setPart);
        auto r = group("Snowshed sheets", shedPart);
        float eave = grade + tall + .36f, peak = eave + .56f, wide = 1.74f;
        float pitch = std::atan2(peak - eave, wide), run = std::hypot(peak - eave, wide) + .1f;
        for (float y : {2.42f, 1.38f, .62f}) {
            for (float s : {-1.f, 1.f}) baulk(w, {s * 1.62f, y, eave - .02f}, {0, y, peak - .07f}, .11f, .14f, fir, seed.child("rafter", int(y * 10) + (s > 0)));
            baulk(w, {0, y, eave - .08f}, {0, y, peak - .1f}, .11f, .11f, fir, seed.child("king", int(y * 10)), X);
        }
        for (float s : {-1.f, 1.f})
            for (float t : {.08f, .5f, .93f}) {
                Vec3 p = lerp(Vec3{s * wide, 0, eave - .02f}, Vec3{0, 0, peak + .04f}, t) + Z * .035f;
                baulk(w, p + Y * .4f, p + Y * 2.78f, .1f, .055f, board, seed.child("purlin", int(t * 100) + (s > 0)));
            }
        int n = 4;
        float width = 2.44f / n;
        for (float s : {-1.f, 1.f})
            for (int i = 0; i < n; ++i) {
                Rng g(seed.child("sheet", i + (s > 0 ? 10 : 0)));
                float tone = g.range(-.6f, .5f), lift = g.range(.002f, .016f), slip = g.range(-.05f, .05f), buckle = g.range(.004f, .022f);
                Mesh m = geom_ops::make_corrugated_sheet(width + .08f, run, .0125f, .076f, .0014f, 72, 14, sheetIron, shedPart);
                for (auto& p : m.positions) {
                    float v = p.y / run + .5f;
                    p.z += lift * (1 - v) + buckle * std::sin(kPi * v) * gradient_noise(Vec3{p.x * 2, p.y * 2, float(i)} + shift) + .028f * smoothstep(.12f, 0, v) * gradient_noise(p * 4 + shift);
                }
                geom_ops::compute_normals(m);
                Mat4 f = move(0, .5f + (i + .5f) * width, 0) * Mat4::rotation_z(s > 0 ? kHalfPi : -kHalfPi) * move(0, -wide - .13f + slip, eave + .02f - .13f * std::tan(pitch)) * Mat4::rotation_x(pitch) * move(0, run * .5f, .075f + .003f * (i % 2));
                r.add(m, f, tone);
            }
        for (float s : {-1.f, 1.f}) {
            Vec3 a{s * .1f, .44f, peak + .1f}, off{s * .1f, 0, -.055f};
            r.bar(a + off * .4f, a + off * .4f + Y * 2.52f, .22f, .004f, sheetIron, normalize(Vec3{s * .32f, 0, 1}));
        }
        // Gable boards close the front above the cap.
        for (int k = 0; k < 13; ++k) {
            float x = -1.38f + .23f * k, top = peak - .05f - (peak - eave) * std::abs(x) / wide;
            if (top - (eave - .04f) < .06f || k == 9) continue;
            baulk(w, {x, 2.52f, eave - .1f}, {x, 2.52f, top}, .035f, .21f, board, seed.child("gable", k), X);
        }
    }

    float bend(float y) const { return .034f * std::max(0.f, y - 2.5f) * std::max(0.f, y - 2.5f) * .62f; }
    Vec3 line(float y, float off) const {
        float slope = (bend(y + .05f) - bend(y - .05f)) / .1f, l = std::sqrt(1 + slope * slope);
        float dip = .012f * gradient_noise(Vec3{y * .7f, off > 0 ? 3.f : 0.f, 0} + shift);
        return {bend(y) + off / l, y - off * slope / l, grade + .06f + dip};
    }
    static constexpr float railEnd = 8.35f;
    void track() {
        auto t = group("Ties", tiePart);
        auto w = group("Rails", railPart);
        int n = int((railEnd + drift) / .56f);
        for (int i = 0; i <= n; ++i) {
            Seed key = seed.child("tie", i);
            Rng r(key);
            float y = -drift + .2f + .56f * i + r.range(-.05f, .05f), skew = r.range(-.05f, .05f), len = r.range(.5f, .62f), sink = r.range(0, .025f);
            Vec3 a = line(y, -len), b = line(y + skew, len);
            baulk(t, a - Z * (.045f + sink), b - Z * (.045f + sink), .155f, .12f, creosote, key.child("log"));
            for (float s : {-1.f, 1.f})
                for (float e : {-1.f, 1.f}) spikes.add(Mat4::translation(line(y, s * gauge * .5f + e * .038f) + Z * .022f) * Mat4::rotation_z(e > 0 ? 0 : kPi));
        }
        for (float s : {-1.f, 1.f}) {
            float off = s * gauge * .5f;
            for (float y = -drift; y < railEnd - .1f; y += .5f) {
                Vec3 a = line(y, off) + Z * .012f, b = line(std::min(y + .502f, railEnd), off) + Z * .012f;
                w.bar(a, b, .068f, .009f, rust);
                w.bar(a + Z * .032f, b + Z * .032f, .011f, .058f, rust);
                w.bar(a + Z * .066f, b + Z * .066f, .034f, .019f, rust);
                w.bar(a + Z * .0763f, b + Z * .0763f, .023f, .0016f, polish);
            }
            // Bolted fish plates at the rail joints.
            for (float y : {-3.6f, .9f, 5.1f}) {
                Vec3 p = line(y, off) + Z * .044f;
                for (float e : {-1.f, 1.f}) w.box(p + X * (e * .012f), {.012f, .4f, .042f}, rust);
                for (float k : {-.14f, -.05f, .05f, .14f}) w.rod(p + Vec3{-.032f, k, 0}, p + Vec3{.032f, k, 0}, .009f, rust, 6);
            }
        }
        // Timber stop block at the tip of the dump.
        Vec3 c = line(railEnd - .12f, 0);
        baulk(t, c + Vec3{-.72f, 0, .22f}, c + Vec3{.72f, .05f, .24f}, .24f, .26f, fir, seed.child("stop"));
        for (float s : {-1.f, 1.f}) {
            baulk(t, c + Vec3{s * .46f, .02f, -.6f}, c + Vec3{s * .46f, .02f, .46f}, .2f, .2f, fir, seed.child("stop", 1 + (s > 0)), Y);
            baulk(t, c + Vec3{s * .46f, .1f, .24f}, c + Vec3{s * .46f, .92f, -.24f}, .16f, .16f, fir, seed.child("stop", 3 + (s > 0)));
        }
    }
    void ore_car() {
        float y = 6.75f;
        Vec3 at = line(y, 0), dir = normalize(line(y + .3f, 0) - line(y - .3f, 0));
        auto w = group("Rocker dump car", carPart).at(Mat4::from_basis(dir, normalize(cross(Z, dir)), Z, at));
        constexpr float r = .165f;
        float rail = .09f;
        for (float x : {-.36f, .36f}) {
            w.rod({x, -.42f, rail + r}, {x, .42f, rail + r}, .028f, rust, 12);
            for (float s : {-1.f, 1.f}) {
                w.at(Mat4::translation({x, s * gauge * .5f, rail + r}) * Mat4::rotation_x(-s * kHalfPi))
                    .lathe({{0, -.045f}, {.05f, -.045f}, {.055f, -.02f}, {r - .03f, -.015f}, {r - .025f, -.03f}, {r + .024f, -.034f}, {r + .024f, -.022f}, {r + .002f, -.012f}, {r - .004f, .032f}, {r - .03f, .034f}, {r - .035f, .012f}, {.055f, .02f}, {.05f, .05f}, {0, .05f}}, 30, rust);
                w.box({x, s * .39f, rail + r}, {.13f, .07f, .12f}, rust, .012f);
            }
        }
        for (float s : {-1.f, 1.f}) w.channel({-.62f, s * .36f, .38f}, {.62f, s * .36f, .38f}, .11f, .05f, -s, rust);
        for (float x : {-.6f, 0.f, .6f}) w.channel({x, -.36f, .38f}, {x, .36f, .38f}, .1f, .045f, 1, rust);
        for (float e : {-1.f, 1.f}) {
            w.box({e * .7f, 0, .38f}, {.12f, .2f, .13f}, rust, .02f);
            w.bar({e * .8f, -.05f, .38f}, {e * .8f, .05f, .38f}, .05f, .035f, rust, X);
        }
        // Riveted steel body, heeled a few degrees on its trunnions.
        auto b = w.at(move(0, 0, .5f) * Mat4::rotation_x(.045f));
        float x0 = .58f, x1 = .74f, y0 = .3f, y1 = .5f, h = .74f;
        std::array<Vec3, 4> lo{{{-x0, -y0, 0}, {x0, -y0, 0}, {x0, y0, 0}, {-x0, y0, 0}}}, hi{{{-x1, -y1, h}, {x1, -y1, h}, {x1, y1, h}, {-x1, y1, h}}};
        b.sheet(lo[3], lo[2], lo[1], lo[0], .012f, rust);
        for (int i = 0; i < 4; ++i) {
            int j = (i + 1) % 4;
            b.sheet(lo[i], lo[j], hi[j], hi[i], .009f, rust, .03f);
            b.bar(hi[i], hi[j], .035f, .055f, rust);
            Vec3 out = normalize(cross(lo[j] - lo[i], hi[i] - lo[i]));
            b.bar(lo[i], hi[i], .05f, .05f, rust, out);
            for (float t : {.33f, .67f}) b.bar(lerp(lo[i], lo[j], t) + out * .008f, lerp(hi[i], hi[j], t) + out * .008f, .045f, .012f, rust, out);
        }
        for (float e : {-1.f, 1.f}) b.box({e * .69f, 0, .16f}, {.1f, .22f, .34f}, rust, .01f);
        auto load = [&](float x, float yy) { return .6f + .15f * (1 - std::pow(std::max(std::abs(x) / .7f, std::abs(yy) / .46f), 2.f)) + .05f * gradient_noise(Vec3{x * 4, yy * 4, 0} + shift); };
        Mesh m;
        m.default_material = waste;
        m.default_part = dumpPart;
        constexpr int n = 14;
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                float x = (2.f * i / n - 1) * .69f, yy = (2.f * j / n - 1) * .455f;
                m.positions.push_back({x, yy, load(x, yy)});
                if (i == n || j == n) continue;
                uint32_t a = j * (n + 1) + i, c = a + 1, d = a + n + 1, e = d + 1;
                m.indices.insert(m.indices.end(), {a, c, e, a, e, d});
            }
        auto cargo = group("Car load", dumpPart).at(b.frame);
        cargo.add(m);
        for (int i = 0; i < 110; ++i) {
            Rng q(seed.child("ore", i));
            float x = q.range(-.6f, .6f), yy = q.range(-.38f, .38f), size = .05f + .15f * std::pow(q.uniform(), 2.f), yaw = q.uniform() * kTwoPi, tip = q.range(-1.f, 1.f);
            block[q.range_int(0, 7)].add(b.frame * move(x, yy, load(x, yy) + .2f * size) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tip) * Mat4::scale(size), tinted(q));
        }
    }
    static InstanceState tinted(Rng& r) {
        float tone = r.range(.62f, 1.28f), warm = r.range(-.07f, .1f);
        InstanceState st;
        st.tint_scale = Vec3{tone * (1 + warm), tone, tone * (1 - warm)};
        st.nir_scale = tone;
        return st;
    }

    float bench(float x, float y) const {
        Vec3 p{x, y, 0};
        float ragged = .4f * fbm(p * .55f + shift, 3) + .1f * gradient_noise(p * 2.1f + shift);
        float wide = lerpf(1.95f, 2.75f, smoothstep(0, 6.5f, y));
        float dx = std::max(0.f, std::abs(x - bend(std::max(0.f, y))) - wide - ragged), dy = std::max(0.f, y - 8.75f - ragged);
        float d = std::hypot(dx, dy);
        float h = grade - .02f - .74f * (std::hypot(d, .22f) - .22f);
        // Scree leans on the cliff to either side of the cut.
        float out = y + 1.3f * std::pow(x / half, 2.f) - .55f;
        float scree = (.95f + .75f * gradient_noise(Vec3{x * .5f, 0, 4} + shift)) * smoothstep(1.7f, 2.8f, std::abs(x)) * smoothstep(half, half - 3, std::abs(x)) - .68f * std::max(0.f, out) + .1f * ragged;
        float low = .02f + .03f * ragged;
        h = std::max({h, scree, low});
        float worn = smoothstep(.62f, .3f, std::abs(std::abs(x - bend(y)) - .02f)) * smoothstep(.2f, 0, d);
        return h + .045f * gradient_noise(p * 1.9f + shift) + .02f * gradient_noise(p * 5) - .03f * worn;
    }
    float edge(Vec3 p) const {
        float dx = std::max(0.f, std::abs(p.x) - half + 1.7f), dy = std::max(0.f, p.y - 7.2f);
        return 3.1f + .7f * fbm(p * .6f + shift, 3) - std::hypot(dx * 1.5f, dy);
    }
    void dump() {
        Mesh& m = *group("Waste dump and scree", dumpPart).mesh;
        m.default_material = waste;
        float hx = half + 1.2f, y0 = -drift - .1f, y1 = 11.2f;
        int nx = std::clamp(int(2 * hx / .078f), 120, 360), ny = 234;
        std::vector<int64_t> slot;
        auto inside = [&](float x, float y) { return y > -1.2f || std::abs(x) < 1.45f; };
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                Vec3 p{(2.f * i / nx - 1) * hx, lerpf(y0, y1, float(j) / ny), 0};
                float rim = edge(p);
                bool keep = rim > -.3f && inside(p.x, p.y);
                slot.push_back(keep ? int64_t(m.positions.size()) : -1);
                if (!keep) continue;
                p.z = bench(p.x, p.y) - .1f * smoothstep(1.2f, -.25f, rim);
                float patch = fbm(p * 1.1f + shift, 3), heap = smoothstep(.08f, .4f, p.z);
                Vec3 rgb = rock * Vec3{.9f, .87f, .84f} * (1 + .5f * patch);
                rgb = lerp(rgb, Vec3{.18f, .102f, .05f}, .35f * smoothstep(.08f, .36f, gradient_noise(p * .6f - shift)));
                rgb = lerp(Vec3{.094f, .064f, .038f} * (1 + .3f * patch), rgb, heap * smoothstep(0, .8f, rim));
                // Boots and shoveled fines tamp a darker lane between the rails.
                float lane = smoothstep(.7f, .25f, std::abs(p.x - bend(std::max(0.f, p.y)))) * smoothstep(9, 8, p.y);
                rgb *= 1 - .3f * lane;
                m.positions.push_back(p);
                m.uvs.push_back({p.x, p.y});
                SurfaceAttrs a;
                a.moisture = env.moisture * (.1f + .6f * lane * smoothstep(1, -2, p.y));
                m.attrs.push_back(a);
                m.vertex_albedo.emplace_back(rgb, 1.35f * rgb.x);
            }
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                int k = j * (nx + 1) + i;
                auto a = slot[k], b = slot[k + 1], d = slot[k + nx + 1], c = slot[k + nx + 2];
                if (std::min({a, b, c, d}) < 0) continue;
                for (auto v : {a, b, c, a, c, d}) m.indices.push_back(uint32_t(v));
            }
        geom_ops::compute_tangents(m);

        auto sites = geom_ops::poisson_disk(seed.child("rafts"), {-hx, -1}, {hx, y1}, .17f);
        for (size_t i = 0; i < sites.size(); ++i) {
            Rng r(seed.child("raft", i));
            Vec3 p{sites[i].x, sites[i].y, 0};
            p.z = bench(p.x, p.y);
            float keep = r.uniform(), pick = r.uniform(), yaw = r.uniform() * kTwoPi;
            float lane = std::abs(p.x - bend(std::max(0.f, p.y)));
            constexpr float e = .09f;
            Vec3 n = normalize(Vec3{bench(p.x - e, p.y) - bench(p.x + e, p.y), bench(p.x, p.y - e) - bench(p.x, p.y + e), 2 * e});
            float steep = smoothstep(.97f, .84f, n.z);
            if (edge(p) < .2f || keep > (lane < .75f ? .16f : .3f + .65f * std::max(steep, smoothstep(.1f, .5f, p.z) * .55f) + .5f * gradient_noise(p + shift))) continue;
            auto f = Basis::from_normal(n);
            (pick < .2f + .6f * steep ? coarse : fine)[r.range_int(0, 4)].add(Mat4::from_basis(f.tangent, f.bitangent, f.normal, p) * Mat4::rotation_z(yaw), tinted(r));
        }
        for (int i = 0; i < 1250; ++i) {
            Rng r(seed.child("rockfall", i));
            float x = r.range(-half + .4f, half - .4f), pick = r.uniform(), big = std::pow(r.uniform(), 4.5f), yaw = r.uniform() * kTwoPi, tip = r.range(-1.2f, 1.2f), tilt = r.range(-.6f, .6f);
            float y, size = .09f + .3f * big;
            if (pick < .5f) {
                y = .7f - 1.3f * std::pow(x / half, 2.f) + std::abs(r.normal(0, .85f));
                size = .1f + .85f * big;
                if (std::abs(x) < 2.35f + size * .5f) continue;
            } else {
                // Tipped muck rolls to the foot of the dump.
                y = r.range(.8f, 10.6f);
                float s = r.chance(.5f) ? 1 : -1;
                x = bend(y) + s * (2.7f + std::abs(r.normal(0, .75f)));
                if (y > 8.6f) x = bend(y) + r.normal(0, 1.7f);
            }
            Vec3 p{x, y, 0};
            if (edge(p) < .1f) continue;
            p.z = bench(x, y) + .16f * size;
            block[r.range_int(0, 7)].add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tip) * Mat4::rotation_y(tilt) * Mat4::scale(size), tinted(r));
        }
        // Loose blocks perched on ledges and caught behind the header.
        for (int i = 0; i < 260; ++i) {
            Rng r(seed.child("perched", i));
            float x = r.range(-half * .72f, half * .72f), s = r.range(.47f, .8f), size = .08f + .4f * std::pow(r.uniform(), 4.f), yaw = r.uniform() * kTwoPi, tip = r.range(-.7f, .7f);
            block[r.range_int(0, 7)].add(Mat4::translation(cliff(x, s).p + Z * (.14f * size)) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tip) * Mat4::scale(size), tinted(r));
        }
        for (int i = 0; i < 130; ++i) {
            Rng r(seed.child("header", i));
            float x = r.range(-1.9f, 1.9f), size = r.range(.08f, .3f), y = r.range(-.18f, .32f), yaw = r.uniform() * kTwoPi, tip = r.range(-1.f, 1.f), lift = r.uniform();
            block[r.range_int(0, 7)].add(move(x, y, grade + tall + .95f + .3f * lift * smoothstep(.35f, -.2f, y)) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tip) * Mat4::scale(size), tinted(r));
        }
    }

    void fittings() {
        auto w = group("Air and water lines", pipePart);
        float z = grade + 1.55f;
        w.rod({-clear + .12f, -drift + .1f, z}, {-clear + .12f, 2.7f, z}, .038f, rust, 14);
        w.rod({-clear + .12f, 2.7f, z}, {-clear + .02f, 3.0f, grade + .1f}, .038f, rust, 14);
        w.rod({-clear + .02f, 3.0f, grade + .08f}, {-2.5f, 5.8f, grade + .06f}, .038f, rust, 14);
        for (float y : {2.3f, .2f, -2.f, -4.2f}) {
            w.rod({-clear + .12f, y - .04f, z}, {-clear + .12f, y + .04f, z}, .056f, rust, 14);
            w.bar({-clear + .12f, y, z}, {-clear + .12f, y, z + .42f}, .006f, .03f, rust, Y);
        }
        w.at(Vec3{-clear + .12f, 2.05f, z}).at(Mat4::rotation_x(0)).lathe({{0, .02f}, {.02f, .02f}, {.02f, .13f}, {.085f, .13f}, {.09f, .14f}, {.085f, .15f}, {0, .15f}}, 20, rust);
        // Spare props and lagging stacked beside the dump.
        auto t = group("Spare timber", setPart);
        for (int i = 0; i < 9; ++i) {
            Rng r(seed.child("spare", i));
            int row = i < 5 ? 0 : i < 8 ? 1 : 2, col = i < 5 ? i : i < 8 ? i - 5 : 0;
            float x = 3.75f + .3f * (col + .5f * row), len = r.range(1.05f, 1.4f), slide = r.range(-.15f, .15f), skew = r.range(-.05f, .05f);
            float base = bench(4.4f, 3.7f) + .22f + .245f * row;
            baulk(t, {x + skew, 3.7f - len + slide, base}, {x - skew, 3.7f + len + slide, base}, .245f, .235f, fir, seed.child("prop", i));
        }
        for (float y : {2.95f, 4.4f}) baulk(t, {3.45f, y, bench(4.4f, 3.7f) + .04f}, {5.35f, y, bench(4.4f, 3.7f) + .04f}, .13f, .13f, board, seed.child("skid", int(y)));
    }

    Prototype bunch(Seed key, bool live) const {
        Prototype p;
        p.name = "Bunchgrass";
        auto& c = p.curves.emplace_back();
        c.name = p.name;
        c.part = grassPart;
        c.material = mat_id(live ? B::LiveGrass : B::DryGrass);
        Rng r(key);
        for (int k = 0; k < 64; ++k) {
            Vec2 d = r.disk();
            float h = r.range(.45f, 1.1f), width = r.range(.004f, .0085f), tone = r.range(-.8f, .8f), splay = r.range(.35f, .8f);
            Vec3 root = Vec3{d.x, d.y, 0} * .16f - Z * .08f, lean = Vec3{d.x + .12f, d.y, 0} * (h * splay);
            c.add_strand({root, root + lean * .22f + Z * (h * .55f), root + lean * .62f + Z * (h * .9f), root + lean + Z * (h * .96f)}, {width, width * .9f, width * .6f, .0006f}, tone);
        }
        return p;
    }
    void grasses() {
        for (size_t i = 0; i < tuft.size(); ++i) tuft[i] = stock(bunch(seed.child("tuft", i), i < 2));
        for (int i = 0; i < 2600; ++i) {
            Rng r(seed.child("bunch", i));
            float x = r.range(-half * .95f, half * .95f), pick = r.uniform(), t = r.uniform(), size = r.range(.16f, .5f), yaw = r.uniform() * kTwoPi;
            Vec3 p;
            if (pick < .74f) {
                p = cliff(x, lerpf(.56f, .995f, t)).p;
                if (p.z < -.05f) continue;
            } else {
                p = {x, lerpf(1.2f, 9.8f, t), 0};
                if (std::abs(x - bend(p.y)) < 2.9f || edge(p) < .2f || r.chance(.55f)) continue;
                p.z = bench(p.x, p.y);
            }
            if (gradient_noise(p * .9f + shift) < -.1f || r.chance(env.burn_severity)) continue;
            bool live = r.chance(saturate(.12f + .8f * env.moisture - .35f * std::abs(env.season - .35f)));
            int kind = live ? r.range_int(0, 1) : r.range_int(2, 5);
            tuft[kind].add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale(size), tinted(r));
        }
        for (auto& g : tuft) place(g);
    }

    void terrain() {
        // Raise a core beneath the knoll. The heading passes through it.
        CutoutVolume hill;
        hill.kind = CutoutVolume::Kind::EmbankmentBerm;
        hill.center = {0, -6.9f, 0};
        hill.half_extents = {half * .24f, .8f, 3};
        hill.target_z = .36f * rise;
        hill.blend_width = 4;
        hill.surface_material = mat_id(B::SierraSoil);
        asset.cutouts.push_back(hill);
        CutoutVolume yard;
        yard.center = {0, 5, 0};
        yard.half_extents = {half - 1, 5.6f, 1};
        yard.blend_width = 3.6f;
        yard.surface_material = mat_id(B::SierraSoil);
        asset.cutouts.push_back(yard);
        CutoutVolume bore;
        bore.kind = CutoutVolume::Kind::TunnelHole;
        bore.center = {0, -drift * .5f + .4f, grade + .5f * tall + .25f};
        bore.axis_x = Y;
        bore.axis_y = X;
        bore.half_extents = {drift * .5f + .6f, clear + .62f, .5f * tall + .75f};
        bore.radius = 0;
        asset.cutouts.push_back(bore);
        auto& t = asset.terrain_hint;
        t.patch_radius = 34;
        t.ground_material = t.accent_material = mat_id(B::SierraSoil);
        t.accent_radius = 12;
        t.relief_amplitude = .6f;
        t.slope_deg = 1.5f;
        t.grass_density = .75f * (1 - env.burn_severity);
        t.preferred_camera_dist = 24;
        t.preferred_target_z = .36f * rise;
    }

    void build() {
        Prototype pin;
        pin.name = "Rail spike";
        Weld h{&pin.meshes.emplace_back(), railPart};
        h.box({0, 0, 0}, {.016f, .016f, .03f}, rust);
        h.box({-.008f, 0, .017f}, {.036f, .026f, .009f}, rust, .002f);
        spikes = stock(std::move(pin));
        for (int i = 0; i < 5; ++i) {
            fine[i] = stock(raft(seed.child("fine", i), .25f, 34, .012f, .05f, waste, dumpPart));
            coarse[i] = stock(raft(seed.child("coarse", i), .27f, 20, .045f, .15f, waste, dumpPart));
        }
        for (int i = 0; i < 8; ++i) {
            Prototype p;
            p.name = "Angular rockfall";
            p.meshes.push_back(chip(seed.child("block", i), 1, 2, waste, talusPart));
            block[i] = stock(std::move(p));
        }
        bedrock();
        ledges();
        heading();
        timbering();
        snowshed();
        track();
        ore_car();
        dump();
        fittings();
        grasses();
        place(spikes);
        for (auto& g : fine) place(g);
        for (auto& g : coarse) place(g);
        for (auto& g : block) place(g);
        for (auto& g : joint) place(g);
        assemble();
        AttrBakeOptions bake;
        bake.ao_radius = 1.1f;
        geom_ops::populate_surface_attrs(asset, bake);
        for (auto& p : asset.prototypes)
            for (auto& m : p.meshes)
                for (auto& a : m.attrs) a.height_above_ground = 1;
        for (auto& m : asset.meshes) {
            bool metal = m.default_part == shedPart;
            soil(m, {.15f, .118f, .085f}, .2f, .34f, metal ? 0 : .12f, metal ? 1.5f : .12f, metal ? Vec3{1.6f, .5f, .5f} : Vec3(1));
            bool stony = m.default_part == rockPart || m.default_part == dumpPart || m.default_part == driftPart;
            for (auto& a : m.attrs) {
                a.height_above_ground = std::max(a.height_above_ground, .2f);
                if (stony) a.drip_factor *= .25f;
            }
        }
        terrain();
        asset.estimated_mass_kg = 2550. * 2 * half * 9 * rise * .55;
        seal();
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "mine_portal_timber_adit";
    asset.category = "structure.mining";
    Portal{{asset, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("mine_portal_timber_adit", "structure.mining",
                    "Timbered mine adit in a fractured cliff with snowshed, narrow gauge track, ore car and waste dump",
                    generate)
