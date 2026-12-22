#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <string>
#include <utility>
#include <vector>

#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using geom_ops::append_mesh;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr auto zinc = mat_id(B::GalvanizedSteel), rust = mat_id(B::RustedSteel);
constexpr auto dark = mat_id(B::DarkInterior), gravelMat = mat_id(B::GravelRoad);

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }
Mat4 turn(float a) { return Mat4::rotation_z(a); }
Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

// Drafting frame: everything is drawn in local axes and merged into one mesh.
struct Rig {
    Mesh* mesh;
    PartId part;
    Mat4 frame{};
    Rig local(const Mat4& xf) const { return {mesh, part, frame * xf}; }
    Rig as(PartId id) const { return {mesh, id, frame}; }
    void add(const Mesh& m, const Mat4& xf = {}, float tint = 0) const {
        append_mesh(*mesh, m, frame * xf, tint);
    }
    void box(Vec3 p, Vec3 size, MaterialId mat, float bevel = 0, float tint = 0) const {
        add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), Mat4::translation(p), tint);
    }
    void drum(float r0, float r1, float lo, float hi, MaterialId mat, int sides = 32, float tint = 0) const {
        add(geom_ops::make_cylinder(r0, r1, hi - lo, sides, 1, mat, part), at(0, 0, lo), tint);
    }
    void pipe(float inner, float outer, float lo, float hi, MaterialId mat, int sides = 32) const {
        add(geom_ops::make_hollow_cylinder(inner, outer, hi - lo, sides, 1, mat, part), at(0, 0, lo));
    }
    Rig aim(Vec3 a, Vec3 b) const {
        auto f = Basis::from_normal(b - a);
        return local(Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }
    void tube(Vec3 a, Vec3 b, float r, MaterialId mat, int sides = 8) const {
        aim(a, b).drum(r, r, 0, length(b - a), mat, sides);
    }
    // Local X runs along the member, local Z stays in the vertical plane.
    Rig along(Vec3 a, Vec3 b) const {
        Vec3 u = normalize(b - a), side = std::abs(u.z) > .999f ? Y : Z;
        Vec3 v = normalize(cross(side, u));
        return local(Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f));
    }
    void beam(Vec3 a, Vec3 b, float w, float h, MaterialId mat, float bevel = 0) const {
        along(a, b).box({}, {length(b - a), w, h}, mat, bevel);
    }
    // Rolled wide-flange section with real web and flange thickness.
    void wide(Vec3 a, Vec3 b, float depth, float flange, MaterialId mat) const {
        auto s = along(a, b);
        float len = length(b - a), t = std::max(.012f, depth * .055f);
        s.box({}, {len, t * .72f, depth - 2 * t}, mat);
        for (float k : {-1.f, 1.f}) s.box(Z * (k * (depth - t) * .5f), {len, flange, t}, mat);
    }
    void sweep(const std::vector<Vec3>& path, float r, MaterialId mat, int sides = 16, int steps = 6) const {
        std::vector<Vec2> section;
        for (int i = 0; i < sides; ++i) {
            Vec3 d = radial(kTwoPi * i / sides);
            section.push_back({d.x * r, d.y * r});
        }
        std::vector<SweepKnot> knots;
        for (Vec3 p : path) knots.push_back({p});
        SweepOptions o;
        o.steps_per_span = steps;
        o.cap_ends = true;
        o.up = std::abs(normalize(path[1] - path[0]).z) > .9f ? X : Z;
        o.material = mat;
        o.part = part;
        add(geom_ops::sweep_profile(section, knots, o));
    }
    // Revolve a section given as (radius, z). Travelling up a line leaves the
    // solid on the axis side, so closed counterclockwise sections face out.
    void lathe(const std::vector<Vec2>& prof, int n, MaterialId mat, float a0 = 0, float a1 = kTwoPi,
               float tint = 0) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        bool closed = a1 - a0 > kTwoPi - 1e-4f;
        for (size_t s = 1; s < prof.size(); ++s) {
            Vec2 p = prof[s - 1], q = prof[s], d = q - p;
            for (int i = 0; i <= n; ++i) {
                float a = closed && i == n ? a0 : lerpf(a0, a1, float(i) / n);
                Vec3 e = radial(a), normal = normalize(e * d.y - Z * d.x);
                for (Vec2 v : {p, q}) {
                    m.positions.push_back(e * v.x + Z * v.y);
                    m.normals.push_back(normal);
                    m.uvs.push_back({a * std::max(p.x, q.x), length(v - prof[0])});
                }
                if (!i) continue;
                uint32_t b = m.positions.size() - 4;
                m.indices.insert(m.indices.end(), {b, b + 2, b + 3, b, b + 3, b + 1});
            }
        }
        add(m, {}, tint);
    }
};

struct Site {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    std::deque<Mesh> store;  // Rigs keep pointers, so the storage must not move.
    float wear = saturate(env.weathering * (.55f + .7f * env.age));
    float snowDepth = saturate(env.snow_load);

    PartId hardware = asset.register_part("Fasteners", "structure.fastener");
    PartId snowPart = asset.register_part("Settled snow", "ground.snow");
    PartId aggregate = asset.register_part("Crushed stone", "ground.gravel");
    PartId weeds = asset.register_part("Volunteer grass", "vegetation.grass");

    MaterialId finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0,
                      B from = B::GalvanizedSteel) {
        auto m = asset.custom_materials.get(mat_id(from));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        if (metal < .5f) {
            m.weathering_tint = {.078f, .058f, .038f};
            m.anisotropy = 0;
            m.thermal_emissivity = std::max(m.thermal_emissivity, .88f);
        }
        return asset.custom_materials.register_material(m);
    }
    MaterialId snowfall() {
        PhysicalMaterial m;
        m.name = "settled_snow";
        m.micro_detail = D::SnowSparkle;
        m.reflectance = Spectrum12::from_rgb_and_nir({.82f, .85f, .89f}, .7f);
        m.roughness = .84f;
        m.subsurface = .7f;
        m.density_kg_m3 = 240;
        m.moisture_darkening = .1f;
        return asset.custom_materials.register_material(m);
    }
    // The cast preset grows moss and slab joints everywhere. Structural members
    // and trafficked slabs keep its reflectance under a plainer micro surface.
    MaterialId masonry(const char* name, B from, D detail, float bump, float rough, float shade = 1) {
        auto m = asset.custom_materials.get(mat_id(from));
        m.name = name;
        m.micro_detail = detail;
        m.bump_strength = bump;
        m.roughness = rough;
        m.weathering_tint = {.092f, .083f, .067f};
        for (float& v : m.reflectance.v) v *= shade;
        return asset.custom_materials.register_material(m);
    }
    MaterialId cast = masonry("formed_concrete", B::CastConcrete, D::LimeMortar, .11f, .8f);
    MaterialId cement = masonry("aged_concrete", B::WeatheredConcrete, D::LimeMortar, .16f, .87f);
    MaterialId paving = masonry("trafficked_slab", B::WeatheredConcrete, D::AsphaltPaving, .15f, .84f, 1.22f);
    MaterialId snow = snowfall();
    MaterialId frame = finish("mill_scale", {.068f, .079f, .078f}, .112f, .54f, .59f);
    MaterialId dull = finish("zinc_carbonate", {.255f, .278f, .286f}, .22f, .47f + .12f * wear, .77f);
    MaterialId yellow = finish("safety_yellow", {.62f, .36f, .03f}, .56f, .46f);
    MaterialId rubber = finish("black_rubber", {.016f, .015f, .014f}, .028f, .82f, 0, B::AsphaltWeathered);

    InstanceGroup repeated(Prototype p) {
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(p));
        return g;
    }
    InstanceGroup fasteners() {
        Prototype p;
        p.name = "Hex head and washer";
        Rig a{&p.meshes.emplace_back(), hardware};
        a.drum(.9f, .9f, -.2f, .16f, dull, 14);
        a.drum(.56f, .53f, .16f, .72f, zinc, 6);
        return repeated(std::move(p));
    }
    InstanceGroup bolts = fasteners();

    Site(AssetGeometry& out, Seed s, const EnvState& e, const AssetParams& p)
        : asset(out), seed(s), env(e), params(p) {}

    Rig group(const char* name, PartId part, const Mat4& xf = {}) {
        auto& m = store.emplace_back();
        m.name = name;
        return {&m, part, xf};
    }
    void bolt(const Rig& a, Vec3 p, Vec3 normal, float r = .022f) {
        auto f = Basis::from_normal(normal);
        Vec3 w = a.frame.transform_point(p);
        InstanceState st;
        st.part_override = a.part;
        st.weathering = wear * .5f;
        if (hash_float(uint32_t(int(w.x * 397) * 73856093) ^ uint32_t(int(w.y * 397) * 19349663) ^
                       uint32_t(int(w.z * 397) * 83492791)) < .55f * wear)
            st.material_override = rust;
        bolts.add(a.frame * Mat4::from_basis(f.tangent, f.bitangent, f.normal, p) * Mat4::scale(r), st);
    }
    void drift(const Rig& a, Vec3 top, Vec2 size, float depth = .11f) const {
        float d = depth * snowDepth;
        if (d < .004f) return;
        a.as(snowPart).box(top + Z * (d * .5f), {size.x - d * .5f, size.y - d * .5f, d}, snow, d * .47f);
    }

    // Posts, knee rail, top rail and toe board along a polyline at foot level.
    void rail(const Rig& a, const std::vector<Vec3>& path, MaterialId mat, float spacing = 1.45f,
              bool toe = true, float height = 1.07f) {
        for (size_t i = 1; i < path.size(); ++i) {
            Vec3 p = path[i - 1], q = path[i];
            for (float z : {height * .52f, height}) a.tube(p + Z * z, q + Z * z, .021f, mat, 8);
            int n = std::max(1, int(std::ceil(length(q - p) / spacing)));
            for (int k = i > 1; k <= n; ++k) {
                Vec3 f = lerp(p, q, float(k) / n);
                a.tube(f - Z * .06f, f + Z * height, .023f, mat, 8);
            }
            if (toe) a.beam(p + Z * .06f, q + Z * .06f, .008f, .1f, mat);
        }
    }
    // Open bar grating: bearing bars across the span over two edge angles.
    void grating(const Rig& a, Vec3 center, Vec2 size, MaterialId mat, float pitch = .06f) const {
        int n = std::max(1, int(size.x / pitch));
        for (int i = 0; i <= n; ++i)
            a.box(center + X * (size.x * (float(i) / n - .5f)), {.009f, size.y, .034f}, mat);
        int m = std::max(1, int(size.y / .3f));
        for (int i = 0; i <= m; ++i)
            a.box(center + Y * (size.y * (float(i) / m - .5f)), {size.x, .012f, .02f}, mat);
        for (float s : {-1.f, 1.f}) {
            a.box(center + Vec3{0, s * size.y * .5f, -.07f}, {size.x, .05f, .16f}, frame);
            a.box(center + Vec3{s * size.x * .5f, 0, -.07f}, {.05f, size.y, .16f}, frame);
        }
    }
    // Flight climbing along local +X from a to b, with treads and side rails.
    void flight(const Rig& a, Vec3 lo, Vec3 hi, float width, MaterialId stringer, MaterialId guard) {
        Vec3 d = hi - lo, run = normalize(Vec3{d.x, d.y, 0}), side = cross(Z, run);
        int n = std::max(2, int(std::lround(d.z / .19f)));
        for (float s : {-1.f, 1.f}) {
            Vec3 o = side * (s * width * .5f);
            a.beam(lo + o, hi + o, .045f, .24f, stringer);
            Vec3 e = o + Z * .1f;
            for (float z : {.5f, .95f}) a.tube(lo + e + Z * z, hi + e + Z * z, .02f, guard);
            int posts = std::max(2, int(length(d) / 1.3f));
            for (int i = 0; i <= posts; ++i) {
                Vec3 p = lerp(lo, hi, float(i) / posts) + e;
                a.tube(p - Z * .1f, p + Z * .95f, .02f, guard);
            }
        }
        auto tread = a.local(Mat4::from_basis(run, side, Z, lo));
        float going = length(Vec3{d.x, d.y, 0}) / n;
        for (int i = 0; i < n; ++i) {
            Vec3 c{going * (i + .5f), 0, d.z * (i + 1) / n - .02f};
            for (int k = 0; k < 5; ++k)
                tread.box(c + X * (going * (k * .22f - .44f)), {.012f, width - .05f, .036f}, dull);
            tread.box(c + X * (going * -.5f), {.03f, width - .05f, .042f}, guard);
        }
    }
    // Local -Y faces away from the wall; rungs span local X.
    void ladder(const Rig& a, float lo, float hi, MaterialId mat, bool cage = true) {
        for (float s : {-1.f, 1.f}) {
            a.box({s * .24f, -.24f, (lo + hi) * .5f + .5f}, {.022f, .068f, hi - lo + 1}, mat);
            for (float z = lo + .5f; z < hi; z += 1.8f) a.box({s * .24f, -.1f, z}, {.05f, .24f, .05f}, mat);
        }
        int n = int((hi - lo) / .3f);
        for (int i = 0; i <= n; ++i) {
            float z = lo + .1f + i * .3f;
            a.tube({-.24f, -.24f, z}, {.24f, -.24f, z}, .013f, mat, 6);
        }
        if (!cage || hi - lo < 3) return;
        auto hoop = [](float t, float z) {
            float r = kPi * (t - .5f) * 1.12f;
            return Vec3{.36f * std::sin(r), -.54f - .37f * std::cos(r), z};
        };
        int hoops = std::max(1, int((hi - lo - 1.4f) / 1.05f));
        for (int j = 0; j <= hoops; ++j) {
            float z = lerpf(lo + 2.3f, hi + 1, float(j) / hoops);
            for (int k = 0; k < 10; ++k) a.beam(hoop(k * .1f, z), hoop((k + 1) * .1f, z), .009f, .05f, mat);
            for (float s : {-1.f, 1.f}) a.beam({s * .36f, -.56f, z}, {s * .24f, -.24f, z}, .009f, .05f, mat);
        }
        for (int k = 0; k <= 6; ++k)
            a.box(hoop(k / 6.f, (lo + hi + 3.3f) * .5f), {.034f, .02f, hi - lo - 1.3f}, mat);
    }

    // Loose stone and weeds along the foot of slabs, where mowers never reach.
    std::array<InstanceGroup, 4> rocks, tufts;
    void prepareScatter() {
        for (int i = 0; i < 4; ++i) {
            RockOptions o;
            o.subdivisions = 1;
            o.part = aggregate;
            o.material = i % 2 ? gravelMat : mat_id(B::SierraGranite);
            Prototype stone;
            stone.name = "Crushed stone";
            stone.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", i), Vec3(1), o));
            rocks[i] = repeated(std::move(stone));
            Prototype clump;
            clump.name = "Rough grass clump";
            clump.curves.resize(2);
            bool lush = env.season > .15f && env.season < .7f;
            for (int k = 0; k < 2; ++k) {
                clump.curves[k].part = weeds;
                clump.curves[k].material = mat_id(k ? B::LiveGrass : B::DryGrass);
            }
            for (int k = 0; k < 72; ++k) {
                Rng r(seed.child("blade", i).child(uint64_t(k)));
                Vec2 q = r.disk();
                float h = r.range(.14f, .42f), w = r.range(.0015f, .0035f), tone = r.range(-.8f, .7f);
                Vec3 out{q.x, q.y, 0}, root = out * .09f - Z * .02f;
                Vec3 tip = root + (out * .66f + X * .12f + Z * (1 - .5f * length(q))) * h;
                clump.curves[r.chance(lush ? .72f : .12f)].add_strand(
                    {root, lerp(root, tip, .4f) + Z * (.13f * h), tip}, {w, w * .8f, .0002f}, tone);
            }
            tufts[i] = repeated(std::move(clump));
        }
    }
    void strew(const char* tag, Vec3 a, Vec3 b, float spread, float perMetre, float grass) {
        int n = int(length(b - a) * perMetre);
        Vec3 side = normalize(cross(b - a, Z));
        for (int i = 0; i < n; ++i) {
            Rng r(seed.child(tag, i));
            float t = r.uniform(), off = r.normal(0, spread), yaw = r.uniform() * kTwoPi;
            Vec3 p = lerp(a, b, t) + side * off;
            float patch = gradient_noise(p * .31f + Vec3(3.7f)) + .6f * gradient_noise(p * 1.1f);
            if (!r.chance(.34f + 1.7f * patch)) continue;
            bool blade = r.chance(grass) && env.burn_severity < .5f;
            float size = blade ? r.range(.35f, 1.05f) : .012f + .06f * std::pow(r.uniform(), 3.f);
            float sy = size * r.range(.6f, 1.f), tone = r.range(.5f, 1.1f);
            float sz = blade ? size * (1 - .6f * snowDepth) : size * .55f;
            InstanceState st;
            st.tint_scale = Vec3(tone);
            st.nir_scale = tone;
            st.snow = snowDepth * .7f;
            int which = r.range_int(0, 3);
            (blade ? tufts : rocks)[which].add(Mat4::translation(p) * turn(yaw) * Mat4::scale({size, sy, sz}),
                                               st);
        }
    }
    // Slab-on-grade cast in bays; each pour cures to its own grey.
    void slabs(const Rig& a, Vec2 lo, Vec2 hi, float top, float bay, MaterialId mat, float depth = .45f) const {
        int nx = std::max(1, int(std::lround((hi.x - lo.x) / bay)));
        int ny = std::max(1, int(std::lround((hi.y - lo.y) / bay)));
        Vec2 d{(hi.x - lo.x) / nx, (hi.y - lo.y) / ny};
        a.box({(lo.x + hi.x) * .5f, (lo.y + hi.y) * .5f, top - depth * .5f - .02f},
              {hi.x - lo.x - .07f, hi.y - lo.y - .07f, depth}, frame);
        for (int i = 0; i < nx; ++i)
            for (int j = 0; j < ny; ++j) {
                float tone = hash_float(uint32_t(i * 131 + j * 977 + 17) ^ uint32_t(seed.value)) - .5f;
                auto pour = geom_ops::make_beveled_box({d.x * .5f - .012f, d.y * .5f - .012f, depth * .5f},
                                                       .012f, mat, a.part);
                // The paving preset reads metre UVs as lane coordinates.
                pour.uvs.assign(pour.positions.size(), {});
                a.add(pour, at(lo.x + (i + .5f) * d.x, lo.y + (j + .5f) * d.y, top - depth * .5f), tone * .9f);
            }
        for (int i = 0; i < nx && snowDepth > .05f; ++i)
            drift(a, {lo.x + (i + .5f) * d.x, (lo.y + hi.y) * .5f, top}, {d.x + .02f, hi.y - lo.y}, .09f);
    }
    // Stone shoulder with a wandering outer edge, feathered under the turf.
    void shoulder(Vec2 lo, Vec2 hi, float width) {
        auto a = group("Gravel shoulder", aggregate);
        Mesh& m = *a.mesh;
        m.default_part = aggregate;
        m.default_material = gravelMat;
        Vec3 shift = Rng(seed.child("shoulder")).unit_sphere() * 19;
        Vec2 span = hi - lo;
        float around = 2 * (span.x + span.y);
        int n = int(around / .28f);
        constexpr int rings = 12, arcs = 14;
        std::vector<std::pair<Vec3, Vec3>> path;  // Foot of the slab and outward direction.
        const Vec3 corner[4] = {{lo.x, lo.y, 0}, {hi.x, lo.y, 0}, {hi.x, hi.y, 0}, {lo.x, hi.y, 0}};
        for (int c = 0; c < 4; ++c) {
            Vec3 p = corner[c], q = corner[(c + 1) % 4], dir = normalize(q - p), out = cross(dir, Z);
            int k = std::max(2, int(n * length(q - p) / around));
            for (int i = 0; i <= k; ++i) path.push_back({lerp(p, q, float(i) / k), out});
            for (int i = 1; i < arcs; ++i) {
                float t = kHalfPi * i / arcs;
                path.push_back({q, out * std::cos(t) + dir * std::sin(t)});
            }
        }
        path.push_back(path.front());
        int nx = int(path.size());
        for (int j = 0; j <= rings; ++j)
            for (int i = 0; i < nx; ++i) {
                float t = float(j) / rings;
                auto [foot, out] = path[i];
                Vec3 rim = foot + out * width;
                float edge =
                    width * (1 + .34f * fbm(rim * .45f + shift, 3) + .12f * gradient_noise(rim * 2.7f + shift));
                Vec3 p = foot + out * (edge * t - .03f);
                p.z = .028f - .062f * std::pow(t, 5.f) + .007f * gradient_noise(p * 3.7f);
                SurfaceAttrs s;
                s.color_jitter =
                    clampf(-.35f + .9f * fbm(p * .8f + shift, 3) - .4f * smoothstep(.75f, 1.f, t), -1, 1);
                s.moisture = .4f * env.moisture;
                m.positions.push_back(p);
                m.uvs.push_back({p.x, p.y});
                m.attrs.push_back(s);
                if (i + 1 == nx || j == rings) continue;
                uint32_t b = m.positions.size() - 1, c = b + nx;
                m.indices.insert(m.indices.end(), {b, c, c + 1, b, c + 1, b + 1});
            }
        geom_ops::compute_tangents(m);
        for (int c = 0; c < 4; ++c) {
            Vec3 p = corner[c], q = corner[(c + 1) % 4], out = cross(normalize(q - p), Z);
            strew(("kerb" + std::to_string(c)).c_str(), p + out * .1f, q + out * .1f, .12f, 26, .3f);
            strew(("bed" + std::to_string(c)).c_str(), p + out * (width * .5f), q + out * (width * .5f),
                  width * .3f, 45, .05f);
            strew(("verge" + std::to_string(c)).c_str(), p + out * width, q + out * width, width * .3f, 45,
                  .7f);
        }
    }
    void wrap() {
        for (auto& m : store)
            if (!m.empty()) asset.meshes.push_back(std::move(m));
        for (auto* set : {&rocks, &tufts})
            for (auto& g : *set)
                if (g.count()) asset.instances.push_back(std::move(g));
        if (bolts.count()) asset.instances.push_back(std::move(bolts));
        geom_ops::populate_surface_attrs(asset);
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }
};

struct Opening {
    float u0, u1, z0, z1;
};
struct Profile {
    float pitch = .3f, depth = .034f, cover = .9f, lap = 7.2f;
};

// Profiled sheet cladding shared by the hall, casing and ducts.
struct Clad : Site {
    using Site::Site;
    // Local frame: X along the wall, Z up the sheet, -Y outdoors. The ridge
    // term lifts sheet heads along a gable.
    void sheet(const Rig& a, float span, float lo, float hi, MaterialId mat, Profile pr = {},
               const std::vector<Opening>& holes = {}, float rake = 0, float grime = 1) {
        int ribs = std::max(1, int(std::lround(span / pr.pitch)));
        float w = span / ribs;
        const std::array<Vec2, 5> cut = {Vec2{0, 0}, {.40f, 0}, {.52f, 1}, {.88f, 1}, {1, 0}};
        Vec3 origin = a.frame.transform_point({});
        uint32_t key = uint32_t(int(origin.x * 91 + origin.y * 57 + origin.z * 31) + 100000);
        Mesh m;
        m.default_material = mat;
        m.default_part = a.part;
        for (int i = 0; i < ribs; ++i) {
            float u0 = i * w - span * .5f, mid = u0 + w * .5f;
            int panel = int((i + .5f) * w / pr.cover);
            float head = hi + rake * (span * .5f - std::abs(mid));
            std::vector<Vec2> runs{{lo, head}};
            for (auto& h : holes) {
                if (mid < h.u0 || mid > h.u1) continue;
                std::vector<Vec2> next;
                for (Vec2 r : runs) {
                    if (h.z1 <= r.x || h.z0 >= r.y) {
                        next.push_back(r);
                        continue;
                    }
                    if (h.z0 > r.x + .02f) next.push_back({r.x, h.z0});
                    if (h.z1 < r.y - .02f) next.push_back({h.z1, r.y});
                }
                runs = std::move(next);
            }
            for (Vec2 r : runs) {
                std::vector<float> zs{r.x};
                for (float z = lo + pr.lap; z < r.y - .3f; z += pr.lap)
                    if (z > r.x + .3f) zs.push_back(z - .001f), zs.push_back(z + .001f);
                zs.push_back(r.y);
                for (size_t k = zs.size() - 1; k > 0; --k) {
                    int cutCount = int((zs[k] - zs[k - 1]) / 1.75f);
                    for (int q = cutCount; q > 0; --q)
                        zs.insert(zs.begin() + k, lerpf(zs[k - 1], zs[k], float(q) / (cutCount + 1)));
                }
                for (size_t f = 1; f < cut.size(); ++f) {
                    uint32_t base = m.positions.size();
                    Vec2 p = cut[f - 1], q = cut[f];
                    Vec3 n = normalize(Vec3{-(q.y - p.y) * pr.depth, -(q.x - p.x) * w, 0});
                    for (size_t k = 0; k < zs.size(); ++k)
                        for (Vec2 c : {p, q}) {
                            float z = zs[k], u = u0 + c.x * w;
                            float top = k + 1 == zs.size() ? rake * (std::abs(mid) - std::abs(u)) : 0;
                            int course = int((z - lo) / pr.lap);
                            float tone = hash_float(key + panel * 7919 + course * 104729) - .5f;
                            Vec3 s{u * 2.3f + key % 97, z * .16f, float(key % 31)};
                            float streak = gradient_noise(s * Vec3{3.1f, 1, 1}) +
                                           .5f * gradient_noise(s * Vec3{9, 1.7f, 1});
                            float under = std::exp(-(r.y - z) / 1.6f), foot = std::exp(-(z - r.x) / .7f);
                            SurfaceAttrs t;
                            t.wear =
                                saturate(grime * wear * (.16f + .34f * streak + .24f * under + .22f * foot));
                            t.color_jitter = clampf(
                                .55f * tone + wear * (-.5f * std::max(0.f, streak) - .22f * foot), -1, 1);
                            t.moisture = .3f * env.moisture * foot;
                            m.positions.push_back({u, -c.y * pr.depth - (course % 2 ? .0025f : 0), z + top});
                            m.normals.push_back(n);
                            m.uvs.push_back({u, z});
                            m.attrs.push_back(t);
                        }
                    for (size_t k = 0; k + 1 < zs.size(); ++k) {
                        uint32_t b = base + 2 * k;
                        m.indices.insert(m.indices.end(), {b, b + 1, b + 3, b, b + 3, b + 2});
                    }
                }
                if (i % 2 == 0)
                    for (float z = lo + .16f; z < r.y; z += 1.8f)
                        if (z > r.x) bolt(a, {u0 + .7f * w, -pr.depth, z}, -Y, .011f);
            }
        }
        m.double_sided = true;
        a.add(m);
    }
    // Pressed flashing round an opening, with a drip tray at the head.
    void surround(const Rig& a, Opening h, MaterialId mat, float w = .13f, float proud = .075f) const {
        float cu = (h.u0 + h.u1) * .5f, cz = (h.z0 + h.z1) * .5f;
        for (float u : {h.u0, h.u1})
            a.box({u, .02f - proud * .5f, cz}, {w, proud + .12f, h.z1 - h.z0 + w}, mat, .008f);
        a.box({cu, .02f - proud * .5f, h.z0}, {h.u1 - h.u0 + w, proud + .14f, w * .8f}, mat, .008f);
        a.box({cu, -proud * .6f, h.z1}, {h.u1 - h.u0 + w * 1.7f, proud + .2f, w}, mat, .008f);
    }
    void louvre(const Rig& a, Opening h, MaterialId mat, MaterialId back, float pitch = .17f) const {
        float cu = (h.u0 + h.u1) * .5f, w = h.u1 - h.u0;
        a.box({cu, .2f, (h.z0 + h.z1) * .5f}, {w, .03f, h.z1 - h.z0}, back);
        for (float z = h.z0 + pitch * .6f; z < h.z1 - .02f; z += pitch)
            a.local(at(cu, .02f, z) * Mat4::rotation_x(.72f)).box({}, {w, pitch * 1.12f, .012f}, mat);
        int posts = int(w / 1.75f);
        for (int i = 1; i <= posts; ++i)
            a.box({h.u0 + w * i / (posts + 1), -.03f, (h.z0 + h.z1) * .5f}, {.05f, .14f, h.z1 - h.z0}, mat);
    }
    void personnel(const Rig& a, float u, float z, MaterialId leaf, MaterialId trim) const {
        a.box({u, .02f, z + 1.06f}, {1.02f, .09f, 2.1f}, leaf, .008f);
        for (float s : {-1.f, 1.f}) a.box({u + s * .54f, -.03f, z + 1.08f}, {.09f, .18f, 2.2f}, trim, .006f);
        a.box({u, -.05f, z + 2.2f}, {1.3f, .24f, .09f}, trim, .006f);
        a.box({u, -.03f, z + 1.58f}, {.42f, .02f, .5f}, dark);
        a.tube({u + .38f, -.02f, z + 1.f}, {u + .38f, -.11f, z + 1.f}, .017f, zinc);
        a.tube({u + .38f, -.1f, z + 1.f}, {u + .25f, -.1f, z + 1.f}, .014f, zinc);
        a.box({u, -.028f, z + .14f}, {.94f, .012f, .24f}, dull);
        a.box({u, -.12f, z + 2.52f}, {.28f, .24f, .14f}, frame, .02f);
    }
};

struct Plant : Clad {
    using Clad::Clad;
    float L = clampf(params.get_float("length", 34), 26, 70), W = clampf(params.get_float("width", 18), 14, 34);
    float ridge = clampf(params.get_float("height", 14), 11, 26);
    float tall = clampf(params.get_float("stack_height", 28), ridge + 4, 60);
    float hx = L * .5f, hy = W * .5f, fall = .09f, eave = ridge - hy * fall;
    static constexpr float plinth = 1.1f;
    float hrsg = hx + 5.4f, boiler = 11.6f, casing = 6.1f, crownZ = ridge + .9f;
    float stackX = hrsg + boiler + 4.1f, stackR = 1.62f;

    PartId slab = asset.register_part("Concrete slab pad", "ground.pavement");
    PartId wall = asset.register_part("Profiled steel cladding", "building.wall");
    PartId roof = asset.register_part("Standing seam roof", "building.roof");
    PartId trim = asset.register_part("Flashings and gutters", "building.framing");
    PartId doors = asset.register_part("Rolling and personnel doors", "building.door");
    PartId glazing = asset.register_part("Clerestory glazing", "building.glass");
    PartId vents = asset.register_part("Roof ventilators", "building.ventilation");
    PartId intake = asset.register_part("Acoustic inlet filter house", "energy.air_intake");
    PartId steam = asset.register_part("Heat recovery steam generator", "energy.boiler");
    PartId stack = asset.register_part("Exhaust stack", "structure.chimney");
    PartId walkways = asset.register_part("Stairs and catwalks", "building.stair");
    PartId trafo = asset.register_part("Generator step-up transformer", "energy.transformer");
    PartId piping = asset.register_part("Steam and feedwater piping", "infrastructure.pipe");

    MaterialId skin = finish("silver_grey_plastisol",
                             clamp(Vec3{params.get_float("wall_r", .34f), params.get_float("wall_g", .365f),
                                        params.get_float("wall_b", .372f)},
                                   0, 1),
                             .37f, .5f);
    MaterialId band = finish("utility_blue_plastisol", {.034f, .092f, .19f}, .22f, .46f);
    MaterialId sheetRoof = finish("weathered_galvalume", {.3f, .32f, .33f}, .3f, .52f, .38f);
    MaterialId flash = finish("dark_flashing", {.05f, .062f, .073f}, .1f, .47f);
    MaterialId lagging = finish("stucco_aluminium_lagging", {.42f, .43f, .43f}, .42f, .46f, .55f);
    MaterialId steel = finish("structural_grey_paint", {.17f, .19f, .2f}, .2f, .5f);
    MaterialId hot = finish("heat_tinted_steel", {.21f, .19f, .165f}, .24f, .52f, .45f);
    MaterialId soot = finish("stack_lip_soot", {.035f, .031f, .027f}, .04f, .85f);
    MaterialId grey = finish("transformer_grey", {.24f, .27f, .27f}, .28f, .42f);
    MaterialId porcelain = finish("brown_porcelain", {.11f, .045f, .024f}, .2f, .2f);
    MaterialId red = finish("signal_red_lens", {.44f, .018f, .012f}, .5f, .18f);
    MaterialId pane() {
        auto m = asset.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = "wired_factory_glass";
        m.reflectance = Spectrum12::from_rgb_and_nir({.06f, .075f, .075f}, .07f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.42f, .5f, .48f}, .4f);
        m.roughness = .09f;
        return asset.custom_materials.register_material(m);
    }
    MaterialId glass = pane();

    void walls() {
        auto base = group("Plinth wall", slab);
        for (float s : {-1.f, 1.f}) {
            // Stem walls break at the doors, which open at slab level.
            auto run = base.local(turn(s > 0 ? kPi : 0) * at(0, -hy + .1f, plinth * .5f - .4f));
            float from = -hx - .05f;
            auto pour = [&](float to) {
                run.box({(from + to) * .5f, 0, 0}, {to - from, .3f, plinth + .8f}, cement, .02f);
            };
            if (s > 0) {
                pour(-2.62f);
                from = 2.62f;
            }
            pour(3.5f);
            from = 4.6f;
            pour(hx + .05f);
            base.box({s * (hx - .1f), 0, plinth * .5f - .4f}, {.3f, W + .1f, plinth + .8f}, cement, .02f);
        }
        auto core = group("Interior shade", trim);
        core.box({0, 0, eave * .5f}, {L - 2.2f, W - 2.2f, eave - .4f}, dark);
        Profile rib;
        rib.pitch = .34f;
        rib.depth = .046f;
        rib.cover = 1.02f;
        rib.lap = 5.9f;
        float strip = eave - 3.3f;
        for (int s : {1, -1}) {
            auto a = group("Long elevation", wall, turn(s > 0 ? kPi : 0) * at(0, -hy, 0));
            std::vector<Opening> holes{{-hx + 1.2f, hx - 1.2f, strip, strip + 1.35f}};
            // Local X mirrors on the +Y elevation. The roller bay stays central.
            Opening roller{-2.6f, 2.6f, 0, 5.6f}, man{3.5f, 4.6f, 0, 2.25f}, duct{6.1f, 10.4f, 6.1f, 8.3f};
            Opening low{-hx + 2, -hx + 6.4f, 2.6f, 4.4f}, mid{hx - 7, hx - 2.6f, 2.6f, 4.4f};
            if (s > 0) {
                holes.insert(holes.end(), {roller, man, duct});
            } else
                holes.insert(holes.end(), {low, mid, man});
            sheet(a, L, plinth, strip - .55f, skin, rib, holes);
            sheet(a, L, strip - .55f, strip + 1.9f, band, rib, holes);
            sheet(a, L, strip + 1.9f, eave, skin, rib);
            a.part = trim;
            a.box({0, -.03f, plinth}, {L + .1f, .2f, .09f}, flash, .01f);
            for (float z : {strip - .55f, strip + 1.9f}) a.box({0, -.05f, z}, {L, .07f, .1f}, flash, .008f);
            for (float u = -hx; u <= hx + .1f; u += L / 6)
                a.box({clampf(u, -hx + .1f, hx - .1f), -.035f, (plinth + eave) * .5f},
                      {.22f, .1f, eave - plinth}, flash, .01f);
            clerestory(a.as(glazing), holes[0]);
            if (s > 0) {
                rollerDoor(a.as(doors), roller);
                personnel(a.as(doors), 4.05f, .1f, band, flash);
            } else {
                for (auto& h : {low, mid}) {
                    louvre(a.as(vents), h, steel, dark);
                    surround(a.as(trim), h, flash);
                }
                personnel(a.as(doors), 4.05f, .1f, band, flash);
            }
            gutter(a.as(trim));
        }
        for (int s : {-1, 1}) {
            auto a = group("Gable elevation", wall, turn(s * kHalfPi) * at(0, -hx, 0));
            Opening big{-2.4f, 2.4f, 1.8f, 6.4f}, vent{-1.8f, 1.8f, eave - 1.7f, eave - .3f};
            Opening door{4.15f, 5.25f, 6.2f, 8.4f};
            std::vector<Opening> holes{vent};
            holes.push_back(s < 0 ? door : big);
            sheet(a, W, plinth, strip - .55f, skin, rib, holes);
            sheet(a, W, strip - .55f, strip + 1.9f, band, rib, holes);
            sheet(a, W, strip + 1.9f, eave, skin, rib, holes, fall);
            a.part = trim;
            a.box({0, -.03f, plinth}, {W + .1f, .2f, .09f}, flash, .01f);
            for (float z : {strip - .55f, strip + 1.9f}) a.box({0, -.05f, z}, {W, .07f, .1f}, flash, .008f);
            for (float e : {-1.f, 1.f}) {
                a.box({e * (hy - .02f), -.03f, (plinth + eave) * .5f}, {.3f, .16f, eave - plinth}, flash,
                      .012f);
                a.beam({0, -.1f, ridge + .02f}, {e * (hy + .3f), -.1f, eave + .02f}, .24f, .3f, flash);
            }
            surround(a, vent, flash);
            louvre(a.as(vents), vent, steel, dark);
            if (s < 0) personnel(a.as(doors), 4.7f, 6.2f, band, flash);
        }
    }

    void clerestory(const Rig& a, Opening h) {
        int n = int((h.u1 - h.u0) / 1.45f);
        float w = (h.u1 - h.u0) / n, mid = (h.z0 + h.z1) * .5f;
        a.box({(h.u0 + h.u1) * .5f, .75f, mid}, {h.u1 - h.u0, .04f, h.z1 - h.z0 + .4f}, dark);
        for (int i = 0; i < n; ++i) {
            float u = h.u0 + (i + .5f) * w, open = hash_float(uint32_t(i * 77 + 9)) < .14f ? .3f : 0;
            auto s = a.local(at(u, .03f, h.z1) * Mat4::rotation_x(-open));
            s.box({0, 0, -.68f}, {w - .1f, .012f, 1.27f}, glass);
            for (float k : {-1.f, 1.f}) s.box({k * (w * .5f - .06f), -.01f, -.68f}, {.06f, .05f, 1.33f}, flash);
            for (float z : {-.04f, -.68f, -1.32f}) s.box({0, -.01f, z}, {w - .06f, .045f, .045f}, flash);
        }
        surround(a.as(trim), h, flash, .12f, .1f);
    }

    void rollerDoor(const Rig& a, Opening h) {
        float w = h.u1 - h.u0;
        for (float z = .12f; z < h.z1 - .3f; z += .115f) {
            float jitter = (hash_float(uint32_t(z * 1000)) - .5f) * .3f;
            a.box({0, .1f, z + .05f}, {w, .028f, .1f}, steel, .011f, jitter);
        }
        a.box({0, .15f, 2.7f}, {w, .02f, 5.4f}, dark);
        a.box({0, .06f, .13f}, {w, .09f, .12f}, rubber, .02f);
        surround(a.as(trim), h, flash, .2f, .1f);
        a.box({0, -.2f, h.z1 + .3f}, {w + .5f, .62f, .6f}, flash, .03f);
        for (float s : {-1.f, 1.f}) {
            auto p = a.as(trim).local(at(s * (w * .5f + .45f), -.75f, 0));
            p.drum(.13f, .13f, -.4f, 1.15f, yellow, 20);
            p.drum(.13f, .04f, 1.15f, 1.21f, yellow, 20);
            for (float z : {.5f, .85f}) p.drum(.134f, .134f, z, z + .14f, rubber, 20);
        }
        a.as(slab)
            .local(at(0, -1.0f, .06f) * Mat4::rotation_x(.07f))
            .box({}, {w + .4f, 1.9f, .16f}, paving, .02f);
    }

    void gutter(const Rig& a) {
        a.box({0, -.26f, eave - .16f}, {L + .5f, .03f, .24f}, flash);
        a.box({0, -.14f, eave - .27f}, {L + .5f, .27f, .03f}, flash);
        for (float s : {-.97f, -.333f, .333f, .97f}) {
            float u = s * hx;
            a.sweep({{u, -.16f, eave - .28f},
                     {u, -.15f, eave - .7f},
                     {u, -.13f, eave - 1.2f},
                     {u, -.13f, .9f},
                     {u, -.17f, .45f},
                     {u, -.4f, .2f}},
                    .075f, steel, 12, 4);
            for (float z = 1.5f; z < eave - 1.5f; z += 2.4f) a.box({u, -.09f, z}, {.24f, .12f, .05f}, dull);
        }
    }

    void roofing() {
        float run = (hy + .34f) * std::sqrt(1 + fall * fall);
        for (int s : {-1, 1}) {
            // The sheet frame points up the wall, so lay it back onto the pitch.
            auto a = group("Roof plane", roof,
                           turn(s > 0 ? kPi : 0) * at(0, -hy - .34f, eave - .34f * fall) *
                               Mat4::rotation_x(-kHalfPi + std::atan(fall)));
            Profile seam;
            seam.pitch = .46f;
            seam.depth = .05f;
            seam.cover = .46f;
            seam.lap = 30;
            sheet(a, L + .7f, 0, run, sheetRoof, seam, {}, 0, 1.25f);
            a.box({0, .09f, run * .5f}, {L + .6f, .14f, run}, frame);
            if (snowDepth > .03f)
                a.as(snowPart).box({0, -.06f - .07f * snowDepth, run * .5f},
                                   {L + .55f, .16f * snowDepth, run - .1f}, snow, .02f);
            for (int i = 0; i < 6; ++i) {
                float u = (i - 2.5f) * L / 6;
                a.as(glazing).box({u, -.062f, run * .47f}, {.86f, .02f, run * .52f}, glass);
                a.as(trim).box({u, -.052f, run * .47f}, {1.f, .02f, run * .55f}, steel);
            }
        }
        auto v = group("Ridge monitor", vents, at(0, 0, ridge));
        v.box({0, 0, .02f}, {L + .7f, .8f, .1f}, flash, .02f);
        float w = L * .62f;
        v.box({0, 0, .5f}, {w, 1.3f, 1.f}, dark);
        for (float s : {-1.f, 1.f}) {
            for (int j = 0; j < 6; ++j)
                v.local(at(0, s * .74f, .16f + j * .14f) * Mat4::rotation_x(-s * .6f))
                    .box({}, {w, .16f, .014f}, steel);
            v.local(at(0, s * .5f, 1.12f) * Mat4::rotation_x(-s * .16f))
                .box({}, {w + .4f, 1.12f, .04f}, sheetRoof, .01f);
            v.box({s * w * .5f, 0, .52f}, {.06f, 1.55f, 1.06f}, steel, .01f);
        }
        for (float u = -w * .5f + 2; u < w * .5f; u += 2) v.box({u, 0, .52f}, {.07f, 1.58f, 1.05f}, steel);
        for (int i = 0; i < 4; ++i)
            for (int s : {-1, 1}) {
                float x = (i - 1.5f) * L * .22f + s * .9f, y = s * hy * .62f;
                auto f = v.local(at(x, y, -std::abs(y) * fall));
                f.box({0, 0, .16f}, {1.5f, 1.5f, .42f}, steel, .03f);
                f.drum(.66f, .6f, .36f, .92f, dull, 32);
                f.pipe(.56f, .62f, .92f, 1.2f, dull, 32);
                f.drum(.55f, .55f, .9f, .93f, dark, 24);
                for (int k = 0; k < 8; ++k)
                    f.local(turn(k * kPi / 4) * at(.3f, 0, 1.06f) * Mat4::rotation_x(.5f))
                        .box({}, {.48f, .16f, .012f}, dull);
                f.drum(.12f, .1f, 1.0f, 1.18f, frame, 16);
            }
    }

    void filterHouse() {
        // Weather-hooded inlet with an acoustic elbow into the compressor bay.
        float w = 7.6f, d = 4.4f, z0 = 4.9f, h = 6.f;
        auto a = group("Inlet filter house", intake, at(-8.25f, hy + 5.1f, 0));
        a.box({0, 0, z0 + h * .5f}, {w - .1f, d - .1f, h - .1f}, frame);
        Profile p;
        p.pitch = .2f;
        p.depth = .022f;
        p.lap = 20;
        for (int k = 0; k < 4; ++k) {
            bool side = k % 2;
            auto f = a.local(turn(k * kHalfPi) * at(0, -(side ? w : d) * .5f, 0));
            if (k == 2) continue;
            sheet(f, side ? d : w, z0, z0 + h, skin, p);
        }
        for (float x : {-1.f, 1.f})
            for (float y : {-1.f, 1.f})
                a.box({x * w * .5f, y * d * .5f, z0 + h * .5f}, {.16f, .16f, h + .1f}, band, .02f);
        // Four tiers of hoods shed rain ahead of the pulse filters.
        auto front = a.local(at(0, d * .5f, 0));
        for (int j = 0; j < 4; ++j) {
            float z = z0 + .32f + j * 1.42f;
            front.box({0, .04f, z + .5f}, {w - .3f, .05f, 1.05f}, dark);
            front.local(at(0, .55f, z + 1.03f) * Mat4::rotation_x(-.62f))
                .box({}, {w - .1f, 1.3f, .035f}, skin, .008f);
            for (int i = 0; i <= 6; ++i) {
                float x = (w - .16f) * (i / 6.f - .5f);
                Mesh gore;
                gore.default_part = intake;
                gore.default_material = skin;
                gore.double_sided = true;
                gore.positions = {{x, .02f, z + 1.4f}, {x, 1.06f, z + .67f}, {x, .02f, z + .2f}};
                gore.indices = {0, 1, 2};
                front.add(gore);
            }
            for (float x = -w * .5f + .3f; x < w * .5f; x += .24f)
                front.box({x, .08f, z + .5f}, {.025f, .05f, 1.f}, dull);
        }
        a.box({0, 0, z0 + h + .06f}, {w + .3f, d + .3f, .14f}, sheetRoof, .03f);
        for (int i = 0; i < 7; ++i)
            a.box({(i - 3) * 1.12f, 0, z0 + h + .16f}, {.05f, d + .2f, .07f}, sheetRoof);
        drift(a, {0, 0, z0 + h + .13f}, {w, d});
        for (float x : {-w * .5f + .25f, 0.f, w * .5f - .25f})
            for (float y : {-d * .5f + .25f, d * .5f - .25f}) {
                a.as(trim).wide({x, y, .25f}, {x, y, z0}, .3f, .28f, steel);
                a.as(slab).box({x, y, -.1f}, {.8f, .8f, .8f}, cement, .04f);
            }
        for (float y : {-d * .5f + .25f, d * .5f - .25f}) {
            a.as(trim).wide({-w * .5f, y, z0 - .14f}, {w * .5f, y, z0 - .14f}, .3f, .2f, steel);
            for (float s : {-1.f, 1.f}) {
                a.beam({s * (w * .5f - .25f), y, .5f}, {0, y, z0 - .4f}, .1f, .1f, steel);
                a.beam({0, y, .5f}, {s * (w * .5f - .25f), y, z0 - .4f}, .1f, .1f, steel);
            }
        }
        // Silencer duct crosses to the wall on its own transition flange.
        auto duct = a.local(at(0, -d * .5f, 7.2f));
        duct.box({0, -1.4f, 0}, {4.1f, 3.1f, 2.05f}, skin, .03f);
        for (float y : {-.35f, -1.1f, -1.85f, -2.6f}) duct.box({0, y, 0}, {4.32f, .1f, 2.27f}, band, .01f);
        // Service gallery wraps the hood face.
        float gz = z0 - .02f;
        a.part = walkways;
        grating(a, {0, d * .5f + 1.55f, gz}, {w + 2.f, .95f}, dull);
        rail(a,
             {{-w * .5f - 1, d * .5f + 1.08f, gz},
              {-w * .5f - 1, d * .5f + 2.f, gz},
              {w * .5f + 1, d * .5f + 2.f, gz},
              {w * .5f + 1, d * .5f + 1.08f, gz}},
             yellow);
        for (float x : {-3.f, 0.f, 3.f})
            a.beam({x, d * .5f - .2f, gz - .9f}, {x, d * .5f + 1.9f, gz - .12f}, .08f, .1f, steel);
        flight(a, {-w * .5f - 7.0f, d * .5f + 1.55f, .1f}, {-w * .5f - 1.f, d * .5f + 1.55f, gz}, .9f, steel,
               yellow);
    }

    void boilerHouse() {
        auto a = group("HRSG casing", steam);
        float x0 = hrsg, x1 = hrsg + boiler, zb = 1.3f, h = crownZ;
        a.box({(x0 + x1) * .5f, 0, (zb + h) * .5f}, {boiler, casing, h - zb}, lagging, .04f);
        Profile p;
        p.pitch = .25f;
        p.depth = .02f;
        p.lap = 4.4f;
        for (int s : {-1, 1}) {
            auto f = a.local(turn(s > 0 ? kPi : 0) *
                             at((s > 0 ? -1 : 1) * (x0 + x1) * .5f, -casing * .5f - .02f, 0));
            sheet(f, boiler, zb, h, lagging, p);
        }
        sheet(a.local(turn(kHalfPi) * at(0, -x1 - .02f, 0)), casing, zb, h, lagging, p);
        // Buckstays: columns and horizontal ties outside the lagging.
        int bays = 6;
        for (int i = 0; i <= bays; ++i) {
            float x = lerpf(x0 + .15f, x1 - .15f, float(i) / bays);
            for (float s : {-1.f, 1.f}) {
                a.wide({x, s * (casing * .5f + .22f), .2f}, {x, s * (casing * .5f + .22f), h + .15f}, .36f,
                       .26f, steel);
                a.as(slab).box({x, s * (casing * .5f + .22f), -.05f}, {.75f, .8f, .8f}, cement, .04f);
            }
            a.wide({x, -casing * .5f - .3f, h + .2f}, {x, casing * .5f + .3f, h + .2f}, .34f, .24f, steel);
        }
        for (float z = zb + .2f; z < h; z += 2.75f)
            for (float s : {-1.f, 1.f})
                a.wide({x0, s * (casing * .5f + .16f), z}, {x1, s * (casing * .5f + .16f), z}, .24f, .16f,
                       steel);

        // Divergent inlet duct from the turbine exhaust flange.
        Mesh d;
        d.default_part = steam;
        d.default_material = hot;
        Vec3 n0{hx - .4f, 2.2f, 0}, n1{x0 + .05f, casing * .5f - .1f, 0};
        auto ring = [&](float t) {
            float e = smoothstep(0, 1, t), y = lerpf(n0.y, n1.y, e), lo = lerpf(1.9f, zb + .1f, e),
                  hi = lerpf(6.3f, h - .3f, e);
            float x = lerpf(n0.x, n1.x, t);
            return std::array<Vec3, 4>{Vec3{x, -y, lo}, {x, y, lo}, {x, y, hi}, {x, -y, hi}};
        };
        for (int k = 0; k < 10; ++k) {
            auto p0 = ring(k * .1f), p1 = ring((k + 1) * .1f);
            for (int i = 0; i < 4; ++i) {
                uint32_t b = d.positions.size();
                d.positions.insert(d.positions.end(), {p0[i], p0[(i + 1) % 4], p1[(i + 1) % 4], p1[i]});
                d.indices.insert(d.indices.end(), {b, b + 1, b + 2, b, b + 2, b + 3});
            }
        }
        d.double_sided = true;
        a.add(d);
        for (float t : {.02f, .2f, .4f, .6f, .8f, .97f}) {
            auto r = ring(t);
            for (int i = 0; i < 4; ++i) {
                Vec3 out = normalize(r[i] - (r[0] + r[2]) * .5f) * .06f;
                Vec3 o2 = normalize(r[(i + 1) % 4] - (r[0] + r[2]) * .5f) * .06f;
                a.beam(r[i] + out, r[(i + 1) % 4] + o2, .16f, .16f, steel);
            }
        }
        for (float x : {hx + 1.6f, hx + 3.9f})
            for (float s : {-1.f, 1.f}) a.wide({x, s * 1.9f, -.2f}, {x, s * 1.9f, 1.75f}, .26f, .24f, steel);

        // Steam drums and their trunks sit across the roof of the casing.
        const std::array<Vec3, 3> drums = {Vec3{x0 + 2, .82f, 0}, {x0 + 5.6f, .66f, 0}, {x0 + 8.9f, .58f, 0}};
        for (Vec3 q : drums) {
            float z = h + .55f + q.y, half = casing * .5f + .1f;
            a.tube({q.x, -half, z}, {q.x, half, z}, q.y, lagging, 40);
            for (float s : {-1.f, 1.f}) {
                auto e = a.aim({q.x, s * half, z}, {q.x, s * (half + 1), z});
                e.drum(q.y, q.y * .82f, 0, q.y * .22f, lagging, 40);
                e.drum(q.y * .82f, q.y * .4f, q.y * .22f, q.y * .4f, lagging, 40);
                e.drum(.26f, .26f, q.y * .38f, q.y * .5f, frame, 24);
                a.box({q.x, s * 1.9f, h + .45f}, {q.y * 1.5f, .3f, .8f}, steel, .02f);
            }
            for (float y : {-1.6f, -.8f, 0.f, .8f, 1.6f})
                a.sweep({{q.x + .2f, y, z + q.y * .7f},
                         {q.x + .8f, y, z + q.y + .1f},
                         {q.x + 1.35f, y, z - .1f},
                         {q.x + 1.4f, y, h - .2f}},
                        .11f, lagging, 12, 5);
            // Pop valves discharge through short rooftop silencers.
            a.tube({q.x, .5f, z}, {q.x, .5f, z + q.y + .7f}, .1f, dull, 12);
            a.tube({q.x, .5f, z + q.y + .7f}, {q.x, .5f, z + q.y + 2.1f}, .3f, lagging, 24);
            a.tube({q.x, .5f, z + q.y + 2.1f}, {q.x, .5f, z + q.y + 2.6f}, .14f, dull, 16);
        }
        // Main steam header drops back to the turbine hall over the inlet duct.
        a.part = piping;
        for (float y : {-1.5f, -.7f}) {
            float r = y < -1 ? .27f : .2f, z = h + 2.3f;
            a.sweep({{x0 + 2, y, h + 1.9f},
                     {x0 + 1.6f, y, z + .1f},
                     {x0 + .6f, y, z + .2f},
                     {x0 - 1.2f, y, z},
                     {x0 - 1.7f, y, z - .7f},
                     {x0 - 1.75f, y, ridge - 3.4f},
                     {x0 - 2.3f, y, ridge - 4.1f},
                     {hx - .3f, y, ridge - 4.2f}},
                    r, lagging, 20);
        }
        decks();
        chimney();
    }

    void decks() {
        auto a = group("HRSG galleries", walkways);
        float y0 = casing * .5f + .45f, x0 = hrsg, x1 = hrsg + boiler;
        int levels = 4;
        float rise = (crownZ + .4f) / levels;
        for (int k = 1; k <= levels; ++k) {
            float z = rise * k;
            for (float s : {-1.f, 1.f}) {
                if (s < 0 && k < 3) continue;
                grating(a, {(x0 + x1) * .5f, s * (y0 + .5f), z}, {boiler + .6f, 1.f}, dull);
                float o = s * (y0 + 1);
                if (s > 0 && k < levels + 1) {
                    // Leave the stair landings open at the east end.
                    rail(a, {{x0 - .3f, s * y0, z}, {x0 - .3f, o, z}, {x1 - 6.5f, o, z}}, yellow);
                    rail(a, {{x1 + .3f, o, z}, {x1 + .3f, s * y0, z}}, yellow);
                } else
                    rail(a, {{x0 - .3f, s * y0, z}, {x0 - .3f, o, z}, {x1 + .3f, o, z}, {x1 + .3f, s * y0, z}},
                         yellow);
                for (int i = 0; i <= 4; ++i) {
                    float x = lerpf(x0 + .3f, x1 - .3f, i / 4.f);
                    a.beam({x, s * (y0 - .1f), z - .95f}, {x, s * (y0 + .95f), z - .12f}, .07f, .09f, steel);
                }
            }
            // Dog-leg stair tower against the gallery edge.
            float s0 = x1 - 5.6f, s1 = x1 - 1.1f, half = z - rise * .5f, yo = y0 + 1.55f;
            flight(a, {s0, yo, z - rise + (k == 1 ? .1f : 0)}, {s1, yo, half}, .92f, steel, yellow);
            flight(a, {s1, yo + 1.05f, half}, {s0, yo + 1.05f, z}, .92f, steel, yellow);
            grating(a, {s1 + .65f, yo + .52f, half}, {1.3f, 2.05f}, dull);
            grating(a, {s0 - .62f, yo + .52f, z}, {1.24f, 2.05f}, dull);
            rail(a,
                 {{s1 + .1f, yo + 1.55f, half},
                  {s1 + 1.3f, yo + 1.55f, half},
                  {s1 + 1.3f, yo - .5f, half},
                  {s1 + .1f, yo - .5f, half}},
                 yellow);
            rail(a, {{s0, yo + 1.55f, z}, {s0 - 1.24f, yo + 1.55f, z}, {s0 - 1.24f, yo - .5f, z}}, yellow);
        }
        float yo = y0 + 1.05f;
        for (float x : {hrsg + boiler - 6.86f, hrsg + boiler + .2f})
            for (float y : {yo, yo + 2.05f}) {
                a.box({x, y, (crownZ + 1.2f) * .5f}, {.16f, .16f, crownZ + 1.8f}, steel);
                a.as(slab).box({x, y, -.12f}, {.6f, .6f, .7f}, cement, .03f);
            }
    }

    void chimney() {
        auto a = group("HRSG stack", stack, at(stackX, 0, 0));
        float r = stackR, h = tall;
        a.as(slab).drum(r + .85f, r + .8f, -.6f, .5f, cement, 48);
        a.drum(r + .3f, r + .3f, .5f, .58f, frame, 64);
        for (int i = 0; i < 24; ++i) bolt(a, radial(i * kTwoPi / 24) * (r + .2f) + Z * .58f, Z, .045f);
        float can = 2.45f;
        int rings = int(std::ceil(h / can));
        for (int j = 0; j < rings; ++j) {
            float lo = .55f + j * (h - .55f) / rings, hi = .55f + (j + 1) * (h - .55f) / rings;
            float tone = (hash_float(uint32_t(j * 311 + 7)) - .5f) * .7f;
            a.drum(r, r, lo, hi, j + 1 == rings ? hot : grey, 72, tone);
            a.drum(r + .035f, r + .035f, lo - .03f, lo + .05f, steel, 72);
        }
        a.pipe(r - .06f, r + .05f, h - .22f, h + .08f, soot, 64);
        a.drum(r - .07f, r - .07f, h - .12f, h + .001f, soot, 48);
        a.drum(r - .1f, r - .1f, h - .2f, h + .012f, dark, 48);
        // Breeching from the casing outlet, with a fabric expansion joint.
        float run = stackX - r * .4f - (hrsg + boiler), cx = -stackX + hrsg + boiler + run * .5f;
        a.box({cx, 0, 7.4f}, {run, 2.6f, 8.2f}, lagging, .03f);
        for (float t : {-.36f, .0f, .3f}) a.box({cx + t * run, 0, 7.4f}, {.13f, 2.8f, 8.4f}, steel, .01f);
        a.box({cx - .18f * run, 0, 7.4f}, {.28f, 2.72f, 8.32f}, rubber, .05f);
        for (float z : {h * .58f, h - 1.9f}) {
            auto p = a.as(walkways).local(at(0, 0, z));
            p.lathe({{r + 1.15f, -.16f},
                     {r + 1.15f, .05f},
                     {r + 1.1f, .05f},
                     {r + 1.1f, 0},
                     {r + .05f, 0},
                     {r + .05f, -.03f},
                     {r + 1.1f, -.04f}},
                    64, dull);
            constexpr int n = 24;
            for (int i = 0; i < n; ++i) {
                Vec3 e = radial(i * kTwoPi / n) * (r + 1.12f), g = radial((i + 1) * kTwoPi / n) * (r + 1.12f);
                p.tube(e, e + Z * 1.1f, .024f, yellow);
                for (float k : {.55f, 1.1f}) p.tube(e + Z * k, g + Z * k, .022f, yellow);
                if (i % 3 == 0) p.beam(radial(i * kTwoPi / n) * r - Z * .9f, e - Z * .1f, .07f, .08f, steel);
            }
            for (int i = 0; i < 4; ++i) {
                Vec3 e = radial(i * kHalfPi + .4f);
                p.tube(e * r + Z * .95f, e * (r + .34f) + Z * .95f, .09f, dull, 16);
                p.tube(e * (r + .3f) + Z * .95f, e * (r + .36f) + Z * .95f, .16f, dull, 16);
            }
        }
        for (int i = 0; i < 3; ++i) {
            Vec3 e = radial(i * kTwoPi / 3 + .9f) * (r + 1.12f) + Z * (h - .85f);
            a.tube(e, e + Z * .25f, .08f, yellow, 12);
            a.tube(e + Z * .25f, e + Z * .55f, .12f, red, 16);
        }
        ladder(a.as(walkways).local(turn(deg_to_rad(160)) * at(0, -r, 0)), .6f, h - 1.9f, dull);
    }

    void transformer() {
        auto a = group("Step-up transformer", trafo, at(9.6f, hy + 5.4f, 0));
        // Blast walls and a stone-filled bund contain an oil fire.
        for (float s : {-1.f, 1.f}) {
            a.as(slab).box({s * 4.5f, -.9f, 2.5f}, {.34f, 7.2f, 6.2f}, cast, .03f, s * .2f);
            a.as(slab).box({s * 4.5f, -.9f, 5.66f}, {.46f, 7.3f, .12f}, cement, .02f);
        }
        a.as(slab).box({0, 2.75f, .05f}, {9.3f, .28f, .72f}, cement, .03f);
        a.as(aggregate).box({0, -.6f, .1f}, {8.7f, 6.5f, .1f}, gravelMat);
        a.as(slab).box({0, -.3f, .12f}, {5.4f, 2.6f, .6f}, cement, .04f);
        for (float s : {-1.f, 1.f}) a.box({0, s * .75f - .3f, .5f}, {5.f, .22f, .22f}, frame);
        a.box({0, -.3f, 2.1f}, {4.5f, 1.95f, 3.f}, grey, .06f);
        a.box({0, -.3f, 3.62f}, {4.72f, 2.15f, .1f}, grey, .02f);
        for (int i = 0; i < 9; ++i)
            for (float s : {-1.f, 1.f})
                a.box({(i - 4) * .52f, -.3f + s * 1.02f, 2.1f}, {.07f, .12f, 2.9f}, grey, .01f);
        for (float s : {-1.f, 1.f}) {
            auto r = a.local(at(s * 3.05f, -.3f, 2.1f));
            for (int i = 0; i < 17; ++i) r.box({0, (i - 8) * .115f, 0}, {.95f, .03f, 2.6f}, grey, .012f);
            for (float z : {-1.2f, 1.2f}) r.tube({s * -.75f, 0, z}, {s * .2f, 0, z}, .1f, grey, 12);
            for (float y : {-.5f, .5f}) {
                r.aim({s * .5f, y, 0}, {s * .75f, y, 0}).pipe(.38f, .42f, 0, .2f, frame, 28);
                for (int k = 0; k < 5; ++k)
                    r.aim({s * .6f, y, 0}, {s, y, 0})
                        .local(turn(k * kTwoPi / 5) * at(.2f, 0, 0))
                        .box({}, {.34f, .12f, .015f}, dull);
            }
        }
        a.tube({-1.7f, -1.05f, 4.62f}, {1.1f, -1.05f, 4.62f}, .42f, grey, 32);
        for (float x : {-1.2f, .6f}) a.beam({x, -1.05f, 3.6f}, {x, -1.05f, 4.3f}, .1f, .12f, frame);
        a.sweep({{1.2f, -1.05f, 4.5f}, {1.6f, -1.f, 4.4f}, {1.75f, -.8f, 4.0f}, {1.75f, -.6f, 3.6f}}, .06f,
                grey, 10, 4);
        for (int i = 0; i < 3; ++i) {
            float x = (i - 1) * 1.45f;
            auto b = a.local(at(x, .25f, 3.66f) * Mat4::rotation_x(-.16f));
            b.drum(.22f, .19f, 0, .35f, grey, 24);
            for (int k = 0; k < 15; ++k) {
                float r = .185f - .005f * k;
                b.drum(r, r * .8f, .35f + k * .105f, .4f + k * .105f, porcelain, 24);
                b.drum(r * .56f, r * .56f, .39f + k * .105f, .46f + k * .105f, porcelain, 16);
            }
            b.drum(.07f, .07f, 1.9f, 2.15f, zinc, 16);
            Vec3 tip = b.frame.transform_point({0, 0, 2.12f});
            // Slack jumpers up to the overhead line gantry.
            CurveSet wire;
            wire.name = "Phase conductor";
            wire.type = CurveSet::CurveType::RoundBSpline;
            wire.part = trafo;
            wire.material = zinc;
            Vec3 to = a.frame.transform_point({x * 1.35f, 4.6f, 8.6f});
            std::vector<Vec3> pts;
            for (int k = 0; k <= 10; ++k) {
                float t = k * .1f;
                pts.push_back(lerp(tip, to, t) - Z * (1.5f * t * (1 - t)));
            }
            wire.add_strand(pts, std::vector<float>(pts.size(), .018f));
            asset.curves.push_back(std::move(wire));
            a.tube({x * 1.35f, 4.6f, 8.6f}, {x * 1.35f, 4.6f, 9.8f}, .035f, dull, 10);
            for (int k = 0; k < 8; ++k)
                a.local(at(x * 1.35f, 4.6f, 8.68f + k * .135f)).drum(.13f, .05f, 0, .05f, porcelain, 20);
            // Isolated-phase bus from the generator breaker.
            a.tube({x * .62f, -5.6f, 5.0f}, {x * .62f, -1.0f, 5.0f}, .3f, lagging, 24);
            a.tube({x * .62f, -1.0f, 5.3f}, {x * .62f, -1.0f, 3.6f}, .24f, lagging, 24);
        }
        a.box({0, -4.2f, 4.55f}, {3.2f, .16f, .2f}, steel);
        for (float s : {-1.f, 1.f}) a.box({s * 1.4f, -4.2f, 2.2f}, {.16f, .16f, 4.7f}, steel);
        a.box({1.65f, .74f, 1.7f}, {.75f, .3f, 1.2f}, grey, .03f);
        // Lattice take-off gantry over the bay mouth.
        for (float s : {-1.f, 1.f}) {
            for (float k : {-1.f, 1.f})
                for (float m : {-1.f, 1.f})
                    a.beam({s * 4.4f + k * .3f, 4.6f + m * .3f, -.2f},
                           {s * 4.4f + k * .2f, 4.6f + m * .2f, 10.2f}, .08f, .08f, zinc);
            for (int j = 0; j < 12; ++j) {
                float z = .3f + j * .82f, e = (j % 2 ? 1.f : -1.f) * .27f;
                for (float m : {-1.f, 1.f}) {
                    a.beam({s * 4.4f - e, 4.6f + m * .27f, z}, {s * 4.4f + e, 4.6f + m * .27f, z + .82f}, .045f,
                           .045f, zinc);
                    a.beam({s * 4.4f + m * .27f, 4.6f - e, z}, {s * 4.4f + m * .27f, 4.6f + e, z + .82f}, .045f,
                           .045f, zinc);
                }
            }
            a.as(slab).box({s * 4.4f, 4.6f, -.1f}, {1.1f, 1.1f, .8f}, cement, .05f);
        }
        for (float m : {-1.f, 1.f})
            for (float z : {9.8f, 10.35f})
                a.beam({-4.7f, 4.6f + m * .22f, z}, {4.7f, 4.6f + m * .22f, z}, .08f, .08f, zinc);
        for (int i = 0; i < 16; ++i) {
            float x = -4.6f + i * .575f, e = i % 2 ? .55f : 0;
            for (float m : {-1.f, 1.f})
                a.beam({x, 4.6f + m * .22f, 9.8f + e}, {x + .575f, 4.6f + m * .22f, 10.35f - e}, .045f, .045f,
                       zinc);
        }
    }

    void yard() {
        auto a = group("Slab pad", slab);
        float x0 = -hx - 3.2f, x1 = stackX + stackR + 3.2f;
        slabs(a, {x0, -hy - 3}, {x1, hy + 11.4f}, .1f, 4.3f, paving);
        a.part = trim;
        for (float s : {-1.f, 1.f}) a.box({s * 2.9f, hy + 6.3f, .104f}, {.12f, 9.8f, .008f}, yellow);
        // West gable stair to the operating floor door.
        a.part = walkways;
        float z = 6.15f, x = -hx - .75f;
        flight(a, {x - .55f, -3.4f, .1f}, {x - .55f, .85f, z * .5f}, 1.f, steel, yellow);
        grating(a, {x - .02f, 1.55f, z * .5f}, {2.1f, 1.4f}, dull);
        rail(a, {{x - 1.05f, .9f, z * .5f}, {x - 1.05f, 2.25f, z * .5f}, {x + .75f, 2.25f, z * .5f}}, yellow);
        flight(a, {x + .5f - .05f, .85f, z * .5f}, {x + .45f, -3.6f, z}, .85f, steel, yellow);
        grating(a, {x + .1f, -4.7f, z}, {1.6f, 2.2f}, dull);
        rail(a, {{x - .7f, -3.6f, z}, {x - .7f, -5.8f, z}, {x + .75f, -5.8f, z}}, yellow);
        for (float y : {2.2f, -5.7f}) {
            float top = y > 0 ? z * .5f : z;
            a.box({x - .95f, y, top * .5f}, {.14f, .14f, top}, steel);
            for (float k : {-.1f, y > 0 ? -1.1f : 1.9f})
                a.beam({x + .8f, y + k, top - 1.f}, {x - .9f, y + k, top - .1f}, .08f, .1f, steel);
        }
        // Feedwater skid beside the boiler, and a rack back to the hall.
        a.part = piping;
        for (int i = 0; i < 2; ++i) {
            auto p = a.local(at(hrsg + 1.6f + i * 3.f, -casing * .5f - 2.4f, .1f));
            p.as(slab).box({0, 0, .12f}, {2.5f, 1.2f, .3f}, cement, .03f);
            p.tube({-1, 0, .75f}, {.1f, 0, .75f}, .32f, band, 28);
            for (int k = 0; k < 9; ++k)
                p.tube({-.92f + k * .1f, 0, .75f}, {-.88f + k * .1f, 0, .75f}, .35f, band, 28);
            p.tube({.1f, 0, .75f}, {.4f, 0, .75f}, .09f, yellow, 16);
            p.tube({.4f, 0, .75f}, {.95f, 0, .75f}, .27f, steel, 28);
            p.sweep(
                {{.68f, 0, 1.f}, {.68f, 0, 1.7f}, {.68f, .4f, 2.4f}, {.68f, 1.6f, 2.5f}, {.68f, 2.2f, 2.5f}},
                .1f, lagging, 14, 4);
        }
        for (int i = 0; i < 5; ++i) {
            float y = -hy + .9f + i * .5f, r = .09f + .03f * ((i * 7) % 4);
            a.tube({hx - .2f, y, 4.7f + r}, {hrsg + boiler * .9f, y, 4.7f + r}, r, i % 2 ? lagging : dull, 16);
        }
        for (float q = hx + 1.5f; q < hrsg + boiler; q += 4) {
            for (float y : {-hy + .5f, -hy + 3.3f}) {
                a.wide({q, y, -.1f}, {q, y, 4.6f}, .2f, .18f, steel);
                a.as(slab).box({q, y, 0}, {.6f, .6f, .5f}, cement, .03f);
            }
            a.wide({q, -hy + .3f, 4.6f}, {q, -hy + 3.5f, 4.6f}, .2f, .16f, steel);
        }

        prepareScatter();
        shoulder({x0, -hy - 3}, {x1, hy + 11.4f}, 3.4f);
        CutoutVolume pad;
        pad.center = {(x0 + x1) * .5f, 4.2f, 0};
        pad.half_extents = {(x1 - x0) * .5f + 5.2f, hy + 7.2f + 5.2f, 2};
        pad.blend_width = 6;
        asset.cutouts.push_back(pad);
        auto& t = asset.terrain_hint;
        t.patch_radius = std::max(72.f, x1 + 34);
        t.slope_deg = .8f;
        t.relief_amplitude = .45f;
        t.ground_material = mat_id(B::MossLichen);
        t.accent_material = mat_id(B::MossLichen);
        t.accent_radius = 34;
        t.grass_density = .12f;
        t.preferred_camera_dist = 2.1f * L;
        t.preferred_target_z = 11;
    }

    void build() {
        walls();
        roofing();
        filterHouse();
        boilerHouse();
        transformer();
        yard();
        asset.estimated_mass_kg = 2350.0 * .45 * (L + 34) * (W + 14.4) + 95.0 * L * W * 2 + 1.15e6;
        wrap();
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "combined_cycle_turbine_hall";
    out.category = "structure.energy";
    Plant(out, seed, env, params).build();
    return true;
}
}  // namespace

SIERRA_DEFINE_ASSET(
    "combined_cycle_turbine_hall", "structure.energy",
    "Steel-clad combined-cycle turbine hall with HRSG, exhaust stack, inlet filter house and transformer bay",
    generate_asset)
