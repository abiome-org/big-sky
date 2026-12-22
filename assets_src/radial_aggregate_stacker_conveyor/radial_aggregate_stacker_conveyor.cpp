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

struct Stacker : Yard {
    float length_m = clampf(params.get_float("length", 26), 16, 42);
    float incline = deg_to_rad(clampf(params.get_float("incline_deg", 16.5f), 8, 21));
    float gauge = .56f, depth = .92f; // Truss half width and height
    Vec3 tail{-12.2f, 0, 1.12f};
    Vec3 dir{std::cos(incline), 0, std::sin(incline)};
    Vec3 head = tail + dir * length_m;
    Mat4 boom = along(tail, head);
    static constexpr float pulley = .25f, carry = .078f;
    // Belt speed throws the stream clear of the head pulley.
    float speed = 2.1f;
    float pileTop = clampf(params.get_float("pile_height", 5.3f), 1, head.z - 1.6f);
    float fall = std::sqrt(2 * (head.z - pileTop) / 9.81f) + .2f;
    Vec3 pileAt = head + Vec3{.25f + speed * fall * dir.x, 0, -head.z};
    float repose = .752f, pileR = pileTop / repose + .35f;
    float axleX = tail.x + dir.x * length_m * .625f;
    Vec3 shift = Rng(seed.child("grain")).unit_sphere() * 41;

    PartId trussPart = asset.register_part("Lattice boom", "structure.truss");
    PartId beltPart = asset.register_part("Troughed rubber belt", "structure.conveyor");
    PartId idlerPart = asset.register_part("Idlers and pulleys", "structure.conveyor");
    PartId hopperPart = asset.register_part("Tail hopper", "structure.hopper");
    PartId mastPart = asset.register_part("Undercarriage and hydraulic mast", "structure.support");
    PartId wheelPart = asset.register_part("Radial travel wheels", "vehicle.wheel");
    PartId drivePart = asset.register_part("Head drive and guards", "structure.machinery");
    PartId basePart = asset.register_part("Pivot anchor pad", "structure.foundation");
    PartId cablePart = asset.register_part("Pull cords and cables", "structure.cable");
    PartId pilePart = asset.register_part("Crushed stone stockpile", "structure.stockpile");
    PartId groundPart = asset.register_part("Yard fines and wheel arc", "ground.gravel");

    MaterialId paint = finish("stacker_enamel",
                              clamp(Vec3{params.get_float("paint_r", .009f), params.get_float("paint_g", .058f),
                                         params.get_float("paint_b", .162f)},
                                    0, .8f),
                              .11f, .43f);
    MaterialId yellow = finish("guard_yellow", {.66f, .33f, .016f}, .56f, .46f);
    MaterialId bare = finish("polished_roll_steel", {.3f, .3f, .295f}, .27f, .34f, .82f, B::GalvanizedSteel);
    MaterialId chrome = finish("cylinder_chrome", {.52f, .53f, .54f}, .5f, .16f, .95f, B::GalvanizedSteel);
    MaterialId motorGray = finish("motor_gray", {.12f, .135f, .14f}, .16f, .5f);
    MaterialId rubber = compound("conveyor_rubber", {.021f, .02f, .019f}, .034f, .74f);
    MaterialId tire = compound("tire_rubber", {.029f, .027f, .025f}, .042f, .86f);
    MaterialId stone = mineral("crushed_quarry_stone", {.128f, .126f, .121f}, .155f, 46);
    MaterialId fines = mineral("stone_screenings", {.118f, .115f, .108f}, .148f, 34, B::GravelRoad);
    MaterialId concrete = mineral("scuffed_concrete", {.196f, .184f, .16f}, .23f, 31);
    Vec3 flour{.205f, .185f, .152f};
    InstanceGroup bolts{};
    std::array<InstanceGroup, 5> fine{};
    std::array<InstanceGroup, 5> coarse{};
    std::array<InstanceGroup, 6> cobble{};

    MaterialId compound(const char* name, Vec3 rgb, float nir, float rough) {
        auto m = asset.custom_materials.get(mat_id(B::AsphaltWeathered));
        m.name = name;
        m.micro_detail = MicroDetailType::StuccoTrowel;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.bump_strength = .05f;
        m.weathering_tint = {.1f, .088f, .068f};
        m.density_kg_m3 = 1150;
        return asset.custom_materials.register_material(m);
    }
    MaterialId mineral(const char* name, Vec3 rgb, float nir, float scale, B base = B::SierraGranite) {
        auto m = asset.custom_materials.get(mat_id(base));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.bump_scale = scale;
        // Washed quarry stone carries no lichen, so use sandy grain here.
        m.micro_detail = base == B::GravelRoad ? MicroDetailType::SoilGravel : MicroDetailType::LimeMortar;
        m.roughness = .92f;
        m.weathering_tint = rgb * Vec3{.62f, .56f, .47f};
        m.density_kg_m3 = 1650;
        return asset.custom_materials.register_material(m);
    }

    void bolt(const Weld& w, Vec3 p, Vec3 n) {
        auto f = Basis::from_normal(n);
        InstanceState st;
        st.part_override = w.part;
        bolts.add(w.frame * Mat4::from_basis(f.tangent, f.bitangent, f.normal, p), st);
    }

    void truss() {
        auto w = group("Boom lattice", trussPart).at(boom);
        int bays = int(std::round(length_m / 1.3f));
        float bay = length_m / bays, top = -.13f, low = top - depth;
        for (float s : {-1.f, 1.f}) {
            float y = s * gauge;
            for (float z : {top, low})
                w.angle({-.2f, y, z}, {length_m + .12f, y, z}, .1f, paint, Vec3{0, 0, z == top ? 1.f : -1.f});
            for (int i = 0; i <= bays; ++i) {
                float x = i * bay;
                // The depth tapers to the head and tail pulleys.
                w.angle({x, y - s * .012f, top}, {x, y - s * .012f, low}, .058f, paint, X);
                if (i < bays) {
                    bool rise = i % 2;
                    w.angle({x + .05f, y - s * .02f, rise ? low + .04f : top - .04f},
                            {x + bay - .05f, y - s * .02f, rise ? top - .04f : low + .04f}, .062f, paint, Y);
                }
                bool upper = i % 2 == 0;
                float z = upper ? top - .07f : low + .07f;
                std::array<Vec2, 5> gusset{{{-.17f, -.08f}, {.17f, -.08f}, {.17f, .02f}, {.08f, .1f}, {-.08f, .1f}}};
                Mat4 face = Mat4::translation({x, y + s * .012f, z}) *
                            Mat4::from_basis(X, Z * (upper ? -1.f : 1.f), Y * (upper ? 1.f : -1.f), {});
                w.at(face).plate(gusset, .01f, paint);
                for (Vec3 q : {Vec3{-.12f, 0, 0}, Vec3{.12f, 0, 0}, Vec3{0, 0, upper ? -.05f : .05f}})
                    bolt(w, Vec3{x, y + s * .018f, z} + q, Y * s);
            }
            // Splice where the boom folds for road transport.
            float joint = length_m * .5f;
            for (float z : {top - .06f, low + .06f}) {
                w.box({joint, y + s * .02f, z}, {.62f, .018f, .15f}, paint, .003f);
                for (int k = 0; k < 8; ++k)
                    bolt(w, {joint - .26f + .075f * k, y + s * .029f, z + (k % 2 ? .04f : -.04f)}, Y * s);
            }
        }
        for (int i = 0; i <= bays; ++i) {
            float x = i * bay;
            w.angle({x, -gauge, low}, {x, gauge, low}, .062f, paint);
            if (i % 2 == 0) w.channel({x, -gauge, top - .07f}, {x, gauge, top - .07f}, .1f, .05f, 1, paint);
            if (i == bays) continue;
            float s = i % 2 ? 1 : -1;
            w.angle({x, -s * gauge, low - .01f}, {x + bay, s * gauge, low - .01f}, .05f, paint);
        }
    }

    // Trough shape at a fraction across the belt. The outer thirds lift to 35
    // degrees and flatten out again ahead of each terminal pulley.
    Vec2 trough(float u, float x) const {
        float open = smoothstep(.1f, 1.5f, x) * smoothstep(length_m - .1f, length_m - 1.6f, x);
        float half = .455f, flat = .158f, a = std::abs(u) * half;
        float wing = std::max(0.f, a - flat), angle = deg_to_rad(35) * open;
        float y = std::min(a, flat) + wing * std::cos(angle);
        return {std::copysign(y, u), wing * std::sin(angle)};
    }
    void belt() {
        auto w = group("Conveyor belt", beltPart).at(boom);
        Mesh m;
        m.default_material = rubber;
        m.default_part = beltPart;
        struct Knot {
            float x, z, nx, nz, sag;
        };
        std::vector<Knot> loop;
        float drop = carry - pulley;
        int run = int(length_m / .22f);
        for (int i = 0; i <= run; ++i) {
            float x = length_m * i / run;
            loop.push_back({x, carry - .007f * (1 - std::cos(kTwoPi * x / 1.3f)), 0, 1, 1});
        }
        for (int i = 1; i < 14; ++i) {
            float a = kHalfPi - kPi * i / 14;
            loop.push_back({length_m + pulley * std::cos(a), drop + pulley * std::sin(a), std::cos(a), std::sin(a), 0});
        }
        for (int i = 0; i <= run; ++i) {
            float x = length_m * (1 - float(i) / run);
            float slack = .028f * std::pow(std::sin(kPi * x / 2.6f), 2.f) * smoothstep(0, 2, std::min(x, length_m - x));
            loop.push_back({x, drop - pulley - slack, 0, -1, 0});
        }
        for (int i = 1; i <= 14; ++i) {
            float a = -kHalfPi - kPi * i / 14;
            loop.push_back({pulley * std::cos(a), drop + pulley * std::sin(a), std::cos(a), std::sin(a), 0});
        }
        constexpr int nu = 14;
        for (float side : {1.f, -1.f}) {
            uint32_t base = m.positions.size();
            for (size_t j = 0; j < loop.size(); ++j)
                for (int i = 0; i <= nu; ++i) {
                    auto& k = loop[j];
                    float u = 2.f * i / nu - 1;
                    Vec2 t = k.sag > 0 ? trough(u, k.x) : Vec2{u * .455f, 0};
                    Vec3 n{k.nx, 0, k.nz};
                    m.positions.push_back(Vec3{k.x, t.x, k.z} + n * (t.y + (side > 0 ? .012f : 0)));
                    m.uvs.push_back({t.x, float(j) * .2f});
                    if (i == nu || j + 1 == loop.size()) continue;
                    uint32_t a = base + j * (nu + 1) + i, b = a + 1, d = a + nu + 1, c = d + 1;
                    if (side > 0) m.indices.insert(m.indices.end(), {a, d, c, a, c, b});
                    else m.indices.insert(m.indices.end(), {a, c, d, a, b, c});
                }
        }
        w.add(m);
    }
    void load() {
        auto w = group("Load on the belt", pilePart).at(boom);
        Mesh m;
        m.default_material = fines;
        m.default_part = pilePart;
        int ny = int(length_m / .16f);
        constexpr int nu = 10;
        auto bed = [&](float x, float u) {
            Vec2 t = trough(u * .67f, x);
            float heap = .112f * (1 + .35f * gradient_noise(Vec3{x * 1.4f, 0, 0} + shift));
            return Vec3{x, t.x, carry + .013f + t.y + heap * (1 - u * u) * smoothstep(1, 2, x)};
        };
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nu; ++i) {
                float x = lerpf(1.25f, length_m + .02f, float(j) / ny), u = 2.f * i / nu - 1;
                Vec3 p = bed(x, u);
                p.z += .012f * gradient_noise(p * 9) - (std::abs(u) == 1 ? .004f : 0.f);
                m.positions.push_back(p);
                m.uvs.push_back({p.y, x});
                if (i == nu || j == ny) continue;
                uint32_t a = j * (nu + 1) + i, b = a + 1, d = a + nu + 1, c = d + 1;
                m.indices.insert(m.indices.end(), {a, d, c, a, c, b});
            }
        w.add(m);
        for (int i = 0; i < int(length_m * 13); ++i) {
            Rng r(seed.child("burden", i));
            float x = lerpf(1.5f, length_m, r.uniform()), u = r.range(-.45f, .45f);
            float yaw = r.uniform() * kTwoPi, size = r.range(.42f, .62f), tone = r.range(.75f, 1.2f);
            InstanceState st;
            st.tint_scale = Vec3(tone);
            st.nir_scale = tone;
            coarse[r.range_int(0, 4)].add(boom * Mat4::translation(bed(x, u)) * Mat4::rotation_z(yaw) *
                                              Mat4::scale(size),
                                          st);
        }
    }

    Prototype troughing_set() const {
        Prototype p;
        p.name = "Troughing idler set";
        Weld w{&p.meshes.emplace_back(), idlerPart};
        w.angle({0, -gauge, -.09f}, {0, gauge, -.09f}, .07f, paint);
        auto roll = [&](Vec3 a, Vec3 b) {
            w.rod(a, b, .057f, bare, 18);
            Vec3 d = normalize(b - a);
            w.rod(a - d * .03f, b + d * .03f, .013f, bare, 8);
        };
        float z = carry - .058f;
        roll({0, -.15f, z}, {0, .15f, z});
        for (float s : {-1.f, 1.f}) {
            Vec3 in{0, s * .185f, z + .012f}, out{0, s * .443f, z + .19f};
            roll(in, out);
            w.bar({0, s * .168f, -.09f}, {0, s * .168f, z + .02f}, .05f, .008f, paint, Y);
            w.bar({0, s * .47f, -.09f}, {0, s * .47f, z + .215f}, .05f, .008f, paint, Y);
            w.bar({0, s * .47f, -.08f}, {0, s * gauge, -.08f}, .06f, .01f, paint);
        }
        return p;
    }
    void idlers() {
        auto set = stock(troughing_set());
        Prototype back;
        back.name = "Return idler";
        Weld w{&back.meshes.emplace_back(), idlerPart};
        w.rod({0, -.5f, 0}, {0, .5f, 0}, .057f, bare, 18);
        w.rod({0, -.57f, 0}, {0, .57f, 0}, .014f, bare, 8);
        for (float s : {-1.f, 1.f}) w.box({0, s * .55f, .1f}, {.06f, .01f, .26f}, paint);
        auto ret = stock(std::move(back));
        for (float x = .55f; x < 2.9f; x += .39f) set.add(boom * move(x, 0, 0));
        for (float x = 3.25f; x < length_m - .8f; x += 1.3f) set.add(boom * move(x, 0, 0));
        for (float x = 2.6f; x < length_m - 1; x += 2.6f)
            ret.add(boom * move(x, 0, carry - 2 * pulley - .07f));
        place(set);
        place(ret);

        auto g = group("Terminal pulleys", idlerPart).at(boom);
        for (float x : {0.f, length_m}) {
            auto drum = g.at(Mat4::translation({x, 0, carry - pulley}) * Mat4::rotation_x(kHalfPi));
            drum.lathe({{0, -.49f}, {pulley - .05f, -.49f}, {pulley - .05f, -.47f}, {pulley - .001f, -.49f},
                        {pulley - .001f, .49f}, {pulley - .05f, .47f}, {pulley - .05f, .49f}, {0, .49f}},
                       32, x > 0 ? rubber : bare);
            drum.rod({0, 0, -.78f}, {0, 0, x > 0 ? 1.02f : .78f}, .04f, bare, 14);
            for (float s : {-1.f, 1.f}) {
                auto b = g.at(Vec3{x, s * .68f, carry - pulley});
                b.box({0, 0, -.02f}, {.27f, .09f, .15f}, motorGray, .02f);
                b.at(Mat4::rotation_x(kHalfPi)).lathe({{0, -.06f}, {.085f, -.055f}, {.085f, .055f}, {0, .06f}}, 16, motorGray);
                b.box({0, 0, -.12f}, {.9f, .13f, .055f}, paint, .004f);
                for (float u : {-.1f, .1f}) bolt(b, {u, 0, .055f}, Z);
            }
        }
        // Screw take-ups move the tail bearings to tension the belt.
        for (float s : {-1.f, 1.f}) {
            g.rod({.14f, s * .68f, carry - pulley}, {.78f, s * .68f, carry - pulley}, .018f, bare, 8);
            g.box({.8f, s * .66f, carry - pulley}, {.03f, .16f, .15f}, paint);
        }
    }

    void drive() {
        auto w = group("Head drive", drivePart).at(boom);
        float x = length_m - .1f, z = carry - pulley;
        // Shaft mounted reducer, sheaves and a pressed belt guard.
        w.box({x + .1f, .9f, z - .05f}, {.34f, .2f, .46f}, motorGray, .03f);
        auto m = w.at(Vec3{x - .95f, .98f, z + .28f}) ;
        motor(m, .15f, .5f);
        w.box({x - .95f, .82f, z + .1f}, {.62f, .5f, .025f}, paint);
        for (float s : {-.26f, .26f}) w.angle({x - .95f + s, .56f, z - .25f}, {x - .95f + s, 1.04f, z + .08f}, .06f, paint);
        std::array<Vec2, 8> guard{{{-1.2f, .06f}, {-1.12f, -.02f}, {-.86f, -.05f}, {.2f, -.36f}, {.36f, -.2f},
                                   {.3f, .12f}, {-.75f, .52f}, {-1.12f, .48f}}};
        w.at(Mat4::translation({x, 1.36f, z - .03f}) * Mat4::from_basis(X, Z, -Y, {})).plate(guard, .15f, yellow);
        // Discharge hood and scraper keep dust off the return strand.
        for (float s : {-1.f, 1.f}) {
            Vec3 a{length_m - .35f, s * .62f, -.45f}, b{length_m + .5f, s * .62f, -.45f}, c{length_m + .62f, s * .62f, .3f},
                d{length_m - .35f, s * .62f, .42f};
            if (s < 0) w.sheet(a, b, c, d, .006f, paint);
            else w.sheet(b, a, d, c, .006f, paint);
        }
        w.sheet({length_m - .35f, -.62f, .42f}, {length_m + .62f, -.62f, .3f}, {length_m + .62f, .62f, .3f},
                {length_m - .35f, .62f, .42f}, .006f, paint, .015f);
        w.sheet({length_m + .62f, -.62f, .3f}, {length_m + .56f, -.62f, -.02f}, {length_m + .56f, .62f, -.02f},
                {length_m + .62f, .62f, .3f}, .012f, rubber);
        w.bar({length_m + .1f, -.6f, z - .33f}, {length_m + .1f, .6f, z - .33f}, .08f, .11f, yellow);
        auto ctrl = group("Control cabinet", drivePart);
        ctrl.box({tail.x + 3.4f, 1.62f, 1.35f}, {.62f, .28f, .86f}, motorGray, .012f);
        ctrl.box({tail.x + 3.4f, 1.62f, 1.81f}, {.72f, .38f, .025f}, motorGray);
        ctrl.box({tail.x + 3.4f, 1.765f, 1.35f}, {.54f, .01f, .76f}, motorGray, .003f);
        ctrl.rod({tail.x + 3.62f, 1.77f, 1.36f}, {tail.x + 3.62f, 1.8f, 1.36f}, .035f, yellow, 12);
        for (float s : {-.22f, .22f}) ctrl.box({tail.x + 3.4f + s, 1.62f, .4f}, {.06f, .06f, 1.1f}, paint);
    }
    // Totally enclosed motor, shaft along +Y.
    void motor(const Weld& w, float r, float len) const {
        auto a = w.at(Mat4::rotation_x(-kHalfPi));
        a.lathe({{0, -len * .5f}, {r * .78f, -len * .5f}, {r * .96f, -len * .44f}, {r * .96f, -len * .26f}, {r * .86f, -len * .25f},
                 {r * .86f, len * .36f}, {r, len * .37f}, {r, len * .44f}, {r * .5f, len * .5f}, {0, len * .5f}},
                24, motorGray);
        for (int i = 0; i < 22; ++i) {
            float t = kTwoPi * i / 22;
            Vec3 d{std::cos(t), std::sin(t), 0};
            a.at(Mat4::from_basis(d, {-d.y, d.x, 0}, Z, d * (r * .92f)))
                .box({0, 0, len * .05f}, {r * .16f, .005f, len * .58f}, motorGray);
        }
        a.rod({0, 0, len * .5f}, {0, 0, len * .72f}, r * .16f, bare, 10);
        w.box({0, 0, r * 1.05f}, {r * .8f, len * .3f, r * .42f}, motorGray, .01f);
        for (float s : {-1.f, 1.f}) w.box({s * r * .72f, 0, -r * .94f}, {r * .42f, len * .5f, .03f}, motorGray);
    }

    void hopper() {
        auto w = group("Feed hopper", hopperPart);
        Vec3 mouth = boom.transform_point({1.65f, 0, .36f});
        float z0 = mouth.z, z1 = z0 + 1.45f, zr = z1 + .3f;
        float ax = .62f, ay = .3f, bx = 1.42f, by = 1.45f;
        auto ring = [&](float hx, float hy, float z) {
            return std::array<Vec3, 4>{{{mouth.x - hx, -hy, z}, {mouth.x + hx, -hy, z}, {mouth.x + hx, hy, z}, {mouth.x - hx, hy, z}}};
        };
        auto lo = ring(ax, ay, z0), hi = ring(bx, by, z1), rim = ring(bx + .02f, by + .02f, zr);
        for (int i = 0; i < 4; ++i) {
            int j = (i + 1) % 4;
            w.sheet(lo[i], lo[j], hi[j], hi[i], .01f, paint, .02f);
            w.sheet(hi[i], hi[j], rim[j], rim[i], .01f, paint, .012f);
            w.bar(rim[i], rim[j], .09f, .09f, paint);
            w.angle(hi[i], hi[j], .08f, paint);
            Vec3 out = normalize(cross(lo[j] - lo[i], hi[i] - lo[i]));
            for (float t : {.17f, .39f, .61f, .83f})
                w.bar(lerp(lo[i], lo[j], t) + out * .035f, lerp(hi[i], hi[j], t) + out * .035f, .012f, .07f, paint, out);
        }
        // Rubber flashing deflects the loader bucket.
        for (int i : {0, 2}) {
            int j = (i + 1) % 4;
            Vec3 lift{0, i ? .1f : -.1f, .24f};
            w.sheet(rim[i], rim[j], rim[j] + lift, rim[i] + lift, .015f, rubber, .06f);
        }
        for (Vec3 c : hi) {
            Vec3 foot{c.x, std::copysign(1.24f, c.y), .1f};
            w.wide_flange(foot, {foot.x, foot.y, c.z - .02f}, .13f, .13f, paint, X);
            w.box({foot.x, foot.y, .1f}, {.26f, .26f, .025f}, paint);
        }
        for (float s : {-1.f, 1.f}) {
            float y = s * 1.24f;
            w.angle({hi[0].x, y, .35f}, {hi[1].x, y, z1 - .3f}, .07f, paint);
            w.channel({hi[0].x, y, z0 - .25f}, {hi[1].x, y, z0 - .25f}, .13f, .05f, s, paint);
        }
        // Skirtboards seal the loading zone.
        auto b = w.at(boom);
        for (float s : {-1.f, 1.f}) {
            b.box({1.95f, s * .31f, .36f}, {2.7f, .01f, .3f}, paint);
            b.box({1.95f, s * .322f, .24f}, {2.7f, .014f, .14f}, rubber);
            for (float x : {.85f, 1.75f, 2.65f, 3.2f}) b.angle({x, s * .32f, .44f}, {x, s * gauge, -.1f}, .045f, paint);
        }
        // Muck drawn down toward the mouth, banked against the plates.
        auto level = [&](float x, float y) {
            float dish = std::max(std::abs(x), std::abs(y));
            return z1 - .3f + .28f * dish * dish + .11f * gradient_noise(Vec3{x * 1.7f, y * 1.7f, 0} + shift);
        };
        Mesh m;
        m.default_material = fines;
        m.default_part = pilePart;
        constexpr int n = 24;
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                float x = 2.f * i / n - 1, y = 2.f * j / n - 1;
                m.positions.push_back({mouth.x + x * 1.38f, y * 1.4f, level(x, y)});
                if (i == n || j == n) continue;
                uint32_t a = j * (n + 1) + i, b = a + 1, d = a + n + 1, c = d + 1;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        group("Hopper charge", pilePart).add(m);
        for (int i = 0; i < 380; ++i) {
            Rng r(seed.child("charge", i));
            float x = r.range(-.9f, .9f), y = r.range(-.9f, .9f), yaw = r.uniform() * kTwoPi, tone = r.range(.6f, 1.15f);
            InstanceState st;
            st.tint_scale = Vec3(tone);
            coarse[r.range_int(0, 4)].add(move(mouth.x + x * 1.38f, y * 1.4f, level(x, y)) * Mat4::rotation_z(yaw), st);
        }
    }

    void pivot() {
        auto w = group("Pivot foundation", basePart);
        w.box({tail.x + 1.3f, 0, -.25f}, {3.9f, 3.3f, .62f}, concrete, .035f);
        auto s = group("Pivot frame", mastPart);
        s.at(Vec3{tail.x + .35f, 0, .06f})
            .lathe({{0, 0}, {.46f, 0}, {.46f, .035f}, {.3f, .04f}, {.3f, .1f}, {.42f, .1f}, {.42f, .14f}, {0, .14f}}, 32, paint);
        for (int i = 0; i < 12; ++i) {
            float a = kTwoPi * i / 12;
            bolt(s, {tail.x + .35f + .38f * std::cos(a), .38f * std::sin(a), .1f}, Z);
        }
        for (float y : {-1.f, 1.f}) {
            Vec3 foot{tail.x + .35f, y * .3f, .19f};
            s.wide_flange(foot, boom.transform_point({.15f, y * gauge, -.2f}), .14f, .12f, paint, X);
            s.wide_flange(foot, boom.transform_point({1.9f, y * gauge, -1.02f}), .12f, .1f, paint, Y);
        }
        s.wide_flange({tail.x + .35f, -.45f, .21f}, {tail.x + .35f, .45f, .21f}, .14f, .14f, paint);
    }

    void wheel(const Weld& w) const {
        // Axis along local Z. The tread sinks slightly into the fines.
        constexpr float r = .56f, h = .19f;
        w.lathe({{.31f, -h * .8f}, {.36f, -h}, {.48f, -h * 1.03f}, {r - .045f, -h * .9f}, {r - .018f, -h * .72f},
                 {r - .01f, 0}, {r - .018f, h * .72f}, {r - .045f, h * .9f}, {.48f, h * 1.03f}, {.36f, h}, {.31f, h * .8f}},
                40, tire);
        for (int i = 0; i < 44; ++i) {
            float a = kTwoPi * i / 44, s = i % 2 ? 1 : -1;
            w.at(Mat4::rotation_z(a) * Mat4::translation({r - .008f, 0, s * h * .43f}) * Mat4::rotation_x(s * .5f))
                .box({}, {.036f, .036f, h * .92f}, tire, .006f);
        }
        w.lathe({{.31f, -h * .8f}, {.33f, -h * .72f}, {.29f, -h * .66f}, {.29f, .02f}, {.14f, .05f}, {.14f, .13f}, {.1f, .15f}, {0, .15f}},
                28, yellow);
        w.lathe({{0, .0f}, {.29f, -.01f}, {.29f, h * .66f}, {.33f, h * .72f}, {.31f, h * .8f}}, 28, yellow);
        for (int i = 0; i < 8; ++i) {
            float a = kTwoPi * i / 8;
            w.rod({.2f * std::cos(a), .2f * std::sin(a), .02f}, {.2f * std::cos(a), .2f * std::sin(a), .075f}, .014f, bare, 6);
        }
    }
    void undercarriage() {
        auto w = group("Undercarriage", mastPart);
        auto wheels = group("Travel wheels", wheelPart);
        float x = axleX, z = 1.12f, spread = 2.15f;
        w.box({x, 0, z}, {.3f, 2 * spread + .3f, .32f}, paint, .012f);
        for (float s : {-1.f, 1.f}) {
            float y = s * spread;
            // Swivel turntable carrying the twin radial wheels.
            w.at(Vec3{x, y, z - .3f}).lathe({{0, 0}, {.24f, 0}, {.24f, .05f}, {.17f, .06f}, {.17f, .14f}, {0, .14f}}, 24, paint);
            w.box({x, y, z - .34f}, {.34f, .34f, .07f}, paint, .01f);
            w.box({x, y, .66f}, {.13f, .22f, .36f}, paint, .01f);
            w.rod({x - .52f, y, .548f}, {x + .52f, y, .548f}, .062f, bare, 14);
            for (float e : {-1.f, 1.f})
                wheel(wheels.at(Mat4::translation({x + e * .29f, y, .548f}) * Mat4::rotation_y(e * kHalfPi) *
                                Mat4::rotation_z(.3f + s)));
            w.at(Vec3{x, y + s * .34f, .72f}).at(Mat4::rotation_z(s > 0 ? 0 : kPi)).box({0, 0, 0}, {.2f, .34f, .2f}, motorGray, .02f);

            // Rear struts locate the axle, the telescoping legs carry the load.
            Vec3 seat{x, s * 1.62f, z + .16f};
            Vec3 rear = boom.transform_point({length_m * .43f, s * (gauge + .06f), -1.02f});
            Vec3 crown = boom.transform_point({length_m * .705f, s * (gauge + .1f), -.98f});
            w.bar(seat, rear, .15f, .15f, paint);
            Vec3 d = crown - seat;
            w.bar(seat, seat + d * .6f, .2f, .2f, paint, X);
            w.bar(seat + d * .5f, crown, .15f, .15f, paint, X);
            w.bar(seat + d * .57f, seat + d * .6f, .24f, .24f, paint, X);
            Vec3 off{-.3f, 0, 0};
            w.rod(seat + off, seat + d * .5f + off, .068f, paint, 18);
            w.rod(seat + d * .5f + off, seat + d * .93f + off, .036f, chrome, 16);
            w.rod(seat + d * .485f + off, seat + d * .505f + off, .08f, paint, 18);
            for (float t : {.02f, .93f}) {
                Vec3 p = seat + d * t;
                w.rod(p + X * -.38f, p + X * .1f, .035f, bare, 12);
                w.box(p + off * .5f, {.4f, .05f, .16f}, paint, .008f);
            }
            for (float t : {.62f, .74f, .86f}) w.rod(seat + d * t - X * .1f, seat + d * t + X * .1f, .022f, bare, 8);
            w.box(crown, {.4f, .07f, .3f}, paint, .01f);
            w.box(rear, {.36f, .06f, .26f}, paint, .01f);
        }
        auto across = [&](float t, float s) {
            Vec3 a{x, s * 1.62f, z + .16f}, b = boom.transform_point({length_m * .705f, s * (gauge + .1f), -.98f});
            return lerp(a, b, t);
        };
        w.bar(across(.56f, -1), across(.56f, 1), .1f, .1f, paint);
        w.angle(across(.05f, -1), across(.55f, 1), .08f, paint);
        w.angle(across(.05f, 1), across(.55f, -1), .08f, paint);
        w.box({x, .5f, z + .3f}, {.36f, .62f, .32f}, motorGray, .02f); // Hydraulic power pack
        motor(w.at(Vec3{x, -.12f, z + .33f}), .11f, .36f);
    }

    void cables() {
        auto line = [&](float r) -> CurveSet& {
            auto& c = asset.curves.emplace_back();
            c.name = "Cable";
            c.type = CurveSet::CurveType::RoundBSpline;
            c.material = r < .005f ? yellow : rubber;
            c.part = cablePart;
            return c;
        };
        auto& cord = line(.003f);
        for (float s : {-1.f, 1.f})
            for (float x = 1; x + 2.6f < length_m; x += 2.6f) {
                std::vector<Vec3> p;
                std::vector<float> r;
                for (int k = 0; k <= 4; ++k) {
                    p.push_back(boom.transform_point({x + .65f * k, s * (gauge + .1f), .1f - .05f * std::sin(kPi * k / 4)}));
                    r.push_back(.0045f);
                }
                cord.add_strand(p, r);
            }
        auto& power = line(.02f);
        std::vector<Vec3> p;
        std::vector<float> r;
        for (int k = 0; k <= int(length_m); ++k) {
            p.push_back(boom.transform_point({float(k) * .985f, gauge + .05f, -.36f - .02f * std::sin(k * 1.7f)}));
            r.push_back(.017f);
        }
        power.add_strand(p, r);
        p.clear();
        r.clear();
        for (int k = 0; k <= 22; ++k) {
            float t = k / 22.f;
            float z = k < 3 ? .95f - .43f * k : .035f + .012f * std::sin(k * 2.1f);
            p.push_back({tail.x + 3.4f - 1.9f * t + .3f * std::sin(5 * t), 1.72f + 5.2f * t + .25f * std::sin(9 * t), z});
            r.push_back(.021f);
        }
        power.add_strand(p, r);
        auto w = group("Cord eyelets", trussPart).at(boom);
        for (float s : {-1.f, 1.f})
            for (float x = 1; x < length_m; x += 2.6f)
                w.bar({x, s * gauge, -.12f}, {x, s * (gauge + .1f), .1f}, .012f, .012f, yellow);
    }

    float cone(Vec3 p) const {
        Vec3 q = p - pileAt;
        q += Vec3{gradient_noise(q * .33f + shift), gradient_noise(q * .33f - shift), 0} * .3f;
        float d = std::hypot(q.x, q.y), bearing = std::atan2(q.y, q.x);
        // The falling stream dimples the apex and rolls coarse stone outward.
        float h = pileTop - repose * (std::hypot(d, .42f) - .3f) - .13f * std::exp(-d * d * 9);
        Vec3 lane{std::cos(bearing) * 5.5f, std::sin(bearing) * 5.5f, .22f * d};
        h += smoothstep(.8f, 4.2f, d) * (.075f * gradient_noise(lane + shift) + .035f * gradient_noise(lane * 2.7f));
        float k = .42f, t = saturate(.5f + .5f * h / k);
        return h * t + k * t * (1 - t) - .03f + .012f * gradient_noise(p * 3.1f + shift);
    }
    void stockpile() {
        Mesh& m = *group("Discharge cone", pilePart).mesh;
        m.default_material = fines;
        float half = pileR + 1.7f;
        int n = std::clamp(int(2 * half / .078f), 100, 300);
        std::vector<int64_t> slot;
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                Vec3 p = pileAt + Vec3{(2.f * i / n - 1) * half, (2.f * j / n - 1) * half, 0};
                float h = cone(p), d = std::hypot(p.x - pileAt.x, p.y - pileAt.y);
                float bearing = std::atan2(p.y - pileAt.y, p.x - pileAt.x);
                Vec3 lane{std::cos(bearing) * 8, std::sin(bearing) * 8, .14f * d};
                float rim = half - .35f - d + .5f * gradient_noise(p * .9f + shift);
                slot.push_back(rim > -.3f ? int64_t(m.positions.size()) : -1);
                if (rim <= -.3f) continue;
                float flank = smoothstep(.02f, .4f, h);
                float streak = gradient_noise(lane + shift) + .6f * gradient_noise(lane * 2.5f + shift);
                // Belt-fed stone near the apex is freshly broken and still damp.
                float fresh = smoothstep(2.6f, .2f, d + .9f * streak);
                Vec3 rgb = Vec3{.118f, .115f, .108f} * (1 + .34f * streak * flank) * (1 - .3f * fresh);
                rgb = lerp(Vec3{.172f, .15f, .12f} * (1 + .3f * gradient_noise(p * .8f)), rgb, flank);
                p.z = h + .035f - .09f * smoothstep(1.1f, -.2f, rim);
                m.positions.push_back(p);
                m.uvs.push_back({p.x, p.y});
                SurfaceAttrs a;
                a.moisture = env.moisture * (.2f + .5f * fresh);
                m.attrs.push_back(a);
                m.vertex_albedo.emplace_back(rgb, 1.25f * rgb.x);
            }
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                int k = j * (n + 1) + i;
                auto a = slot[k], b = slot[k + 1], d = slot[k + n + 1], c = slot[k + n + 2];
                if (std::min({a, b, c, d}) < 0) continue;
                for (auto v : {a, b, c, a, c, d}) m.indices.push_back(uint32_t(v));
            }
        geom_ops::compute_tangents(m);
    }
    void lay(InstanceGroup& g, Vec3 p, float yaw, float size, const InstanceState& st) const {
        constexpr float e = .09f;
        auto z = [&](float x, float y) { return std::max(0.f, cone({x, y, 0})) + .035f; };
        p.z = z(p.x, p.y);
        auto f = Basis::from_normal({z(p.x - e, p.y) - z(p.x + e, p.y), z(p.x, p.y - e) - z(p.x, p.y + e), 2 * e});
        g.add(Mat4::from_basis(f.tangent, f.bitangent, f.normal, p) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
    }
    void scatter() {
        float half = pileR + 1.2f;
        auto sites = geom_ops::poisson_disk(seed.child("rafts"), Vec2(-half), Vec2(half), .155f);
        for (size_t i = 0; i < sites.size(); ++i) {
            Rng r(seed.child("raft", i));
            Vec3 p = pileAt + Vec3{sites[i].x, sites[i].y, 0};
            float d = length(sites[i]), h = cone(p);
            float bearing = std::atan2(sites[i].y, sites[i].x);
            float streak = gradient_noise(Vec3{std::cos(bearing) * 7, std::sin(bearing) * 7, .16f * d} + shift);
            float keep = r.uniform(), pick = r.uniform(), yaw = r.uniform() * kTwoPi, size = r.range(.8f, 1.2f);
            float shade = r.range(.84f, 1.14f) * (1 + .28f * streak) * (1 - .24f * smoothstep(2.4f, .2f, d));
            if (d > half || keep > lerpf(.14f * smoothstep(1.4f, 0, d - pileR), .97f, smoothstep(.02f, .3f, h))) continue;
            bool big = pick < smoothstep(.65f, .05f, h / pileTop + .34f * streak);
            InstanceState st;
            st.tint_scale = Vec3{shade, shade * .99f, shade * .965f};
            st.nir_scale = shade;
            lay((big ? coarse : fine)[r.range_int(0, 4)], p, yaw, size, st);
        }
        auto drop = [&](Rng& r, Vec3 p, float size, float sink) {
            float yaw = r.uniform() * kTwoPi, tip = r.range(-1.f, 1.f), shade = r.range(.72f, 1.2f);
            InstanceState st;
            st.tint_scale = Vec3{shade, shade * .985f, shade * .955f};
            st.nir_scale = shade;
            cobble[r.range_int(0, 5)].add(Mat4::translation(p + Z * (sink * size)) * Mat4::rotation_z(yaw) *
                                              Mat4::rotation_x(tip) * Mat4::scale(size),
                                          st);
        };
        for (int i = 0; i < 1100; ++i) {
            Rng r(seed.child("toe", i));
            float a = r.uniform() * kTwoPi, size = .06f + .15f * std::pow(r.uniform(), 4.f);
            float d = pileR - .4f + r.normal(0, .42f);
            Vec3 p = pileAt + Vec3{std::cos(a) * d, std::sin(a) * d, 0};
            p.z = std::max(0.f, cone(p)) + .035f;
            drop(r, p, size, .2f);
        }
        // Discharge stream frozen in flight.
        Vec3 release = boom.transform_point({length_m + .1f, 0, carry + .06f});
        for (int i = 0; i < 620; ++i) {
            Rng r(seed.child("stream", i));
            float t = fall * r.uniform(), v = speed * r.range(.9f, 1.09f);
            float y = r.normal(0, .12f) * (1 + .5f * t), thick = r.normal(0, .035f + .05f * t);
            float size = .022f + .075f * std::pow(r.uniform(), 2.f);
            Vec3 p = release + dir * (v * t) + Vec3{thick, y, thick - 4.905f * t * t};
            if (p.z < cone(p)) continue;
            drop(r, p, size, 0);
        }
        // Carryback and spillage under the boom, thickest at the tail.
        for (int i = 0; i < 1500; ++i) {
            Rng r(seed.child("spill", i));
            float u = std::pow(r.uniform(), 2.2f), y = r.normal(0, .55f + .6f * u);
            Vec3 p{tail.x - .5f + u * (axleX - tail.x + 1), y, 0};
            bool pad = std::abs(p.x - tail.x - 1.3f) < 1.95f && std::abs(y) < 1.65f;
            p.z = pad ? .06f : 0;
            float size = .015f + .06f * std::pow(r.uniform(), 3.f), yaw = r.uniform() * kTwoPi, keep = r.uniform();
            if (keep < .12f) {
                InstanceState st;
                st.tint_scale = Vec3(1.1f);
                fine[r.range_int(0, 4)].add(Mat4::translation(p) * Mat4::rotation_z(yaw), st);
            } else
                drop(r, p, size, .25f);
        }
    }
    void wheel_arc() {
        Mesh& m = *group("Radial wheel path", groundPart).mesh;
        m.default_material = mat_id(B::GravelRoad);
        for (float y : {-1.f, 1.f})
            for (float e : {-.29f, .29f}) {
                uint32_t base = m.positions.size();
                float r = axleX + e - tail.x - .35f, start = std::asin(y * 2.15f / r);
                float sweep = 3.4f / r;
                constexpr int nu = 14;
                int nv = 220;
                for (int j = 0; j <= nv; ++j)
                    for (int i = 0; i <= nu; ++i) {
                        float v = 2.f * j / nv - 1, u = 2.f * i / nu - 1;
                        float a = start + v * sweep, d = r + u * .24f;
                        Vec3 p{tail.x + .35f + d * std::cos(a), d * std::sin(a), 0};
                        float in = smoothstep(.86f, .7f, std::abs(u)) * smoothstep(1, .7f, std::abs(v));
                        float lug = smoothstep(-.2f, .3f, std::sin(kTwoPi * (a * r / .16f + (u > 0 ? .5f : 0) + .6f * std::abs(u))));
                        float worn = saturate(.8f + gradient_noise(p * 1.4f + shift));
                        p.z = .019f * in - .012f * (1 - in) + .011f * lug * in * worn;
                        Vec3 rgb = Vec3{.172f, .15f, .123f} * (1 - in * worn * (.62f - .2f * lug));
                        m.positions.push_back(p);
                        m.uvs.push_back({u, a * r});
                        m.vertex_albedo.emplace_back(rgb, 1.2f * rgb.x);
                        if (i == nu || j == nv) continue;
                        uint32_t k = base + j * (nu + 1) + i, up = k + nu + 1;
                        m.indices.insert(m.indices.end(), {k, k + 1, up + 1, k, up + 1, up});
                    }
            }
        geom_ops::compute_tangents(m);
    }

    void build() {
        Prototype hex;
        hex.name = "Structural bolt";
        Weld h{&hex.meshes.emplace_back(), trussPart};
        h.rod({0, 0, -.002f}, {0, 0, .004f}, .019f, bare, 12);
        h.rod({0, 0, .004f}, {0, 0, .016f}, .014f, bare, 6);
        bolts = stock(std::move(hex));
        for (int i = 0; i < 5; ++i) {
            fine[i] = stock(raft(seed.child("fine", i), .23f, 44, .012f, .042f, stone, pilePart));
            coarse[i] = stock(raft(seed.child("coarse", i), .26f, 26, .03f, .1f, stone, pilePart));
        }
        for (int i = 0; i < 6; ++i) {
            Prototype p;
            p.name = "Broken stone";
            p.meshes.push_back(chip(seed.child("cobble", i), 1, 1, stone, pilePart));
            cobble[i] = stock(std::move(p));
        }
        truss();
        belt();
        load();
        idlers();
        drive();
        hopper();
        pivot();
        undercarriage();
        cables();
        stockpile();
        scatter();
        wheel_arc();
        place(bolts);
        for (auto& g : fine) place(g);
        for (auto& g : coarse) place(g);
        for (auto& g : cobble) place(g);
        assemble();
        AttrBakeOptions bake;
        bake.ao_radius = .7f;
        geom_ops::populate_surface_attrs(asset, bake);
        for (auto& p : asset.prototypes)
            for (auto& m : p.meshes)
                for (auto& a : m.attrs) a.height_above_ground = 1;
        for (auto& m : asset.meshes) soil(m, flour, .22f, .45f, .5f, .5f);

        CutoutVolume pad;
        pad.center = {(tail.x + pileAt.x + pileR) * .5f, 0, 0};
        pad.half_extents = {(pileAt.x + pileR - tail.x) * .5f + 2, pileR + 1.4f, 1};
        pad.blend_width = 4;
        pad.surface_material = mat_id(B::GravelRoad);
        asset.cutouts.push_back(pad);
        auto& t = asset.terrain_hint;
        t.patch_radius = length_m * 1.35f;
        t.ground_material = t.accent_material = mat_id(B::GravelRoad);
        t.accent_radius = 11;
        t.relief_amplitude = .4f;
        t.slope_deg = 1;
        t.grass_density = .12f * (1 - env.burn_severity);
        t.preferred_camera_dist = 1.35f * length_m;
        t.preferred_target_z = head.z * .45f;
        asset.estimated_mass_kg = 640 * length_m + 1650. * kPi / 3 * pileR * pileR * pileTop;
        seal();
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "radial_aggregate_stacker_conveyor";
    asset.category = "structure.mining";
    Stacker{{asset, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("radial_aggregate_stacker_conveyor", "structure.mining",
                    "Radial stacking conveyor on a wheeled hydraulic undercarriage building a crushed stone cone",
                    generate)
