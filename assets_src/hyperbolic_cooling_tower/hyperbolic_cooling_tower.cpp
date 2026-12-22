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

struct Tower : Site {
    using Site::Site;
    float H = clampf(params.get_float("height", 55), 32, 130);
    float R = clampf(params.get_float("base_diameter", 42) * .5f, .3f * H, .55f * H);
    float sill = clampf(params.get_float("intake_height", .108f * H), 3.5f, 11);
    float level = clampf(params.get_float("water_level", .46f), .15f, .7f);
    int pairs = std::clamp(int(std::lround(kTwoPi * R / 4.25f)), 20, 72);
    float waist = .552f * R, throat = .775f * H;
    float focal = throat / std::sqrt(R * R / (waist * waist) - 1);
    float curb = .92f, poolR = R + 2.1f;

    float shell(float z) const {
        float q = (z - throat) / focal;
        return waist * std::sqrt(1 + q * q);
    }
    float slope(float z) const { return waist * waist * (z - throat) / (focal * focal * shell(z)); }
    float thick(float z) const {
        return .19f + .42f * std::exp(-(z - sill) / 2.6f) + .16f * smoothstep(H - 2.4f, H - .3f, z);
    }
    Vec3 on(float a, float z, float off = 0) const {
        Vec3 n = normalize(radial(a) - Z * slope(z));
        return radial(a) * shell(z) + Z * z + n * off;
    }

    PartId veil = asset.register_part("Hyperbolic shell", "tower.concrete");
    PartId struts = asset.register_part("Diagonal intake columns", "tower.column");
    PartId basin = asset.register_part("Collection basin", "tower.basin");
    PartId pool = asset.register_part("Circulating water", "water.surface");
    PartId packing = asset.register_part("Fill and drift eliminators", "tower.fill");
    PartId crown = asset.register_part("Stiffening ring walkway", "tower.platform");
    PartId beacon = asset.register_part("Obstruction lights", "infrastructure.beacon");
    PartId access = asset.register_part("Stairs and ladder", "building.ladder");
    PartId piping = asset.register_part("Circulating water mains", "infrastructure.pipe");
    PartId apron = asset.register_part("Perimeter apron", "ground.pavement");

    MaterialId poured() {
        auto m = asset.custom_materials.get(cast);
        m.name = "slipform_concrete";
        // The lift and panel pattern is drawn per vertex on the real formwork
        // grid, so the generic slab joints of the cast preset must stay out.
        m.micro_detail = D::LimeMortar;
        m.bump_strength = .12f;
        m.bump_scale = 26;
        m.roughness = .86f;
        m.weathering_tint = {.094f, .086f, .07f};
        return asset.custom_materials.register_material(m);
    }
    MaterialId skin = poured();
    MaterialId wet = finish("submerged_slab", {.026f, .031f, .024f}, .03f, .7f, 0, B::DampSoil);
    MaterialId pvc = finish("fouled_pvc_film", {.088f, .093f, .08f}, .16f, .62f, 0, B::LimeMortar);
    MaterialId blade = finish("eliminator_blade", {.15f, .165f, .158f}, .25f, .5f, 0, B::LimeMortar);
    MaterialId main = finish("sea_green_enamel", {.075f, .15f, .135f}, .22f, .42f);
    MaterialId motor = finish("motor_blue", {.035f, .075f, .15f}, .12f, .4f);
    MaterialId signal = finish("signal_red_lens", {.46f, .018f, .012f}, .5f, .16f);
    MaterialId water() {
        auto m = asset.custom_materials.get(mat_id(B::ShallowWater));
        m.name = "treated_circulating_water";
        m.transmittance = Spectrum12::from_rgb_and_nir({.16f, .25f, .23f}, .01f);
        m.bump_strength = .05f;
        return asset.custom_materials.register_material(m);
    }
    MaterialId liquid = water();

    void surface(bool inner) {
        auto a = group(inner ? "Shell intrados" : "Shell extrados", veil);
        Mesh& m = *a.mesh;
        m.default_part = veil;
        m.default_material = skin;
        const float lift = 1.5f;
        int lifts = std::max(8, int(std::lround((H - sill) / lift)));
        int panels = inner ? 48 : 96;
        const std::vector<float> du =
            inner ? std::vector<float>{0, .5f} : std::vector<float>{0, .024f, .27f, .5f, .73f, .976f};
        const std::vector<float> dv =
            inner ? std::vector<float>{0, .5f} : std::vector<float>{0, .035f, .27f, .5f, .73f, .965f};
        std::vector<float> us, vs;
        for (int i = 0; i < panels; ++i)
            for (float d : du) us.push_back((i + d) / panels);
        us.push_back(1);
        for (int j = 0; j < lifts; ++j)
            for (float d : dv) vs.push_back((j + d) / lifts);
        vs.push_back(1);
        Vec3 shift = Rng(seed.child("pour")).unit_sphere() * 37;
        uint32_t key = uint32_t(seed.child("panel").value);
        int nx = int(us.size());
        for (size_t j = 0; j < vs.size(); ++j)
            for (int i = 0; i < nx; ++i) {
                float u = i + 1 == nx ? 0 : us[i], v = vs[j], z = lerpf(sill, H, v), th = u * kTwoPi;
                Vec3 e = radial(th), n = normalize(e - Z * slope(z));
                Vec3 p = on(th, z, inner ? -thick(z) : 0);
                int col = std::min(panels - 1, int(us[i] * panels + 1e-3f));
                int row = std::min(lifts - 1, int(v * lifts + 1e-3f));
                float pu = us[i] * panels - col, pv = v * lifts - row;
                float joint = inner ? 0
                                    : std::max(.75f * float(pv < .03f || pv > .97f),
                                               .42f * float(pu < .02f || pu > .98f));
                float pour = hash_float(key + row * 7919) - .5f;
                float board = hash_float(key + row * 7919 + (col + 1) * 104729) - .5f;
                // Runoff starts at the rim and hugs meridians, thinning as it falls.
                float drop = H - z;
                Vec3 q = shift + e * 9.f;
                float rill = gradient_noise(q * Vec3{4.6f, 4.6f, 1} + Z * (z * .045f)) +
                             .55f * gradient_noise(q * Vec3{13, 13, 1} + Z * (z * .09f));
                float cap = std::exp(-drop / 2.8f);
                float run = smoothstep(-.02f, .62f, rill + .32f * std::exp(-drop / 11)) *
                            (.42f + .58f * std::exp(-drop / 19));
                float lime =
                    smoothstep(.36f, .66f, gradient_noise(q * Vec3{8, 8, 1} - Z * (z * .07f) + Vec3(9))) *
                    smoothstep(-.1f, .35f, gradient_noise(p * .19f + shift));
                float cloud = fbm(p * .11f + shift, 4);
                float base = std::exp(-(z - sill) / 1.9f);
                float grime = saturate(wear * (1.02f * run + .62f * cap + .42f * base * (.6f + cloud)));
                float tone = 1 + .13f * pour + .1f * board + .22f * cloud + .13f * wear * lime;
                if (hash_float(key + row * 337 + col * 6151) > 1 - .018f * wear) tone *= 1.17f;
                tone *= 1 - joint * (.2f + .16f * wear);
                Vec3 rgb = lerp(Vec3{.292f, .28f, .249f} * tone, {.088f, .083f, .07f}, .9f * grime);
                float nir = lerpf(.315f * tone, .118f, .9f * grime);
                if (inner) {
                    // Saturated plume keeps the inside dark, with biofilm low down.
                    float film = saturate(.45f + cloud + .5f * run);
                    rgb = lerp(Vec3{.135f, .131f, .114f} * tone, {.052f, .06f, .038f}, film);
                    nir = lerpf(.15f * tone, .13f, film);
                }
                float soot = env.burn_severity * smoothstep(.7f * H, 0, z + 6 * cloud);
                rgb = lerp(rgb, {.024f, .022f, .02f}, .85f * soot);
                nir = lerpf(nir, .03f, .85f * soot);
                m.positions.push_back(p);
                m.normals.push_back(inner ? -n : n);
                m.uvs.push_back({us[i] * kTwoPi * R, z});
                m.vertex_albedo.emplace_back(rgb, nir);
                SurfaceAttrs s;
                s.wear = wear * (.12f + .3f * grime);
                s.moisture = inner ? .4f : .3f * env.moisture * (cap + base);
                m.attrs.push_back(s);
                if (i + 1 == nx || j + 1 == vs.size()) continue;
                uint32_t b = m.positions.size() - 1, c = b + nx;
                if (inner)
                    m.indices.insert(m.indices.end(), {b, c, c + 1, b, c + 1, b + 1});
                else
                    m.indices.insert(m.indices.end(), {b, b + 1, c + 1, b, c + 1, c});
            }
        geom_ops::compute_tangents(m);
    }

    void edges() {
        auto a = group("Lintel and crown", veil);
        float r = shell(sill), t = thick(sill);
        a.lathe({{r - t - .04f, sill + .5f},
                 {r - t - .04f, sill - .3f},
                 {r + .1f, sill - .34f},
                 {r + .13f, sill + .34f},
                 {r - .02f, sill + .52f}},
                192, skin);
        float top = shell(H), inset = thick(H);
        a.lathe({{top + .03f, H - .5f},
                 {top + .06f, H + .06f},
                 {top - inset - .03f, H + .06f},
                 {top - inset - .03f, H - .5f}},
                192, skin);
        // Cantilevered ring: soffit haunch, fascia, deck and a drip upstand.
        a.part = crown;
        float z = H - 1.05f, in = shell(z) - .04f, out = in + 1.32f;
        a.lathe({{in, z - .62f},
                 {out - .1f, z - .24f},
                 {out, z - .2f},
                 {out, z + .12f},
                 {out - .13f, z + .12f},
                 {out - .16f, z},
                 {in, z}},
                192, skin);
        if (snowDepth > .03f)
            a.as(snowPart).lathe(
                {{out - .17f, z}, {out - .24f, z + .16f * snowDepth}, {in, z + .24f * snowDepth}}, 192, snow);
    }

    void columns() {
        auto a = group("V-strut intake colonnade", struts);
        float step = kTwoPi / pairs, w = clampf(.0128f * H, .5f, 1.1f);
        float zb = .62f, zt = sill - .1f, rb = R + .02f, rt = shell(sill) - thick(sill) * .42f;
        for (int i = 0; i < pairs; ++i) {
            float th = i * step;
            auto foot = a.local(turn(th));
            float tone = (hash_float(uint32_t(i * 71 + 5)) - .5f) * .6f;
            foot.box({R + .03f, 0, -.05f}, {1.5f, 1.9f, 1.32f}, cement, .07f, tone);
            foot.box({R + .03f, 0, .66f}, {1.1f, 1.45f, .16f}, cast, .05f, tone);
            for (float s : {-1.f, 1.f}) {
                Vec3 p = radial(th + s * step * .085f) * rb + Z * zb;
                Vec3 q = radial(th + s * step * .455f) * rt + Z * zt;
                Vec3 d = normalize(q - p), out = normalize(radial(th) - d * dot(radial(th), d));
                Mat4 xf = Mat4::from_basis(cross(out, d), out, d, (p + q) * .5f);
                a.local(xf).box({}, {w * .82f, w * 1.12f, length(q - p) + .12f}, cement, .07f, tone + .12f * s);
            }
            // Capital block where neighbouring struts share the lintel.
            auto cap = a.local(turn(th + step * .5f));
            cap.box({rt, 0, sill - .34f}, {w * 1.45f, w * 2.3f, .5f}, cast, .08f, tone);
        }
    }

    void pit() {
        auto a = group("Basin ring wall", basin);
        a.lathe({{poolR + .36f, -.8f},
                 {poolR + .36f, curb - .03f},
                 {poolR + .33f, curb},
                 {poolR + .03f, curb},
                 {poolR, curb - .03f},
                 {poolR, .02f}},
                192, cement);
        // A biofilm collar marks the usual operating range on the wet face.
        a.lathe({{poolR - .006f, level + .16f}, {poolR - .006f, .02f}}, 192, mat_id(B::ConcreteDampAlgae));
        a.lathe({{poolR + .1f, .035f}, {.01f, .035f}}, 96, wet);
        auto w = group("Basin water", pool);
        float r = poolR - .004f;
        Mesh& m = *w.mesh;
        m.default_part = pool;
        m.default_material = liquid;
        constexpr int n = 192;
        for (float k : {0.f, .5f, 1.f})
            for (int i = 0; i <= n; ++i) {
                m.positions.push_back(radial(i == n ? 0 : kTwoPi * i / n) * (r * k) + Z * level);
                m.normals.push_back(Z);
                if (k == 0 || !i) continue;
                uint32_t c = m.positions.size() - 1, b = c - n - 1;
                m.indices.insert(m.indices.end(), {b - 1, c - 1, c, b - 1, c, b});
            }
        geom_ops::compute_tangents(m);
        // Fill supports stand in the rain zone behind the colonnade.
        auto c = group("Fill support frame", struts);
        float reach = shell(sill) - 1.4f;
        const float bay = 3.9f;
        int k = int(reach / bay);
        for (int i = -k; i <= k; ++i) {
            float half = std::sqrt(std::max(0.f, reach * reach - i * i * bay * bay));
            c.box({i * bay, 0, sill - .02f}, {.3f, 2 * half, .5f}, cement, .02f);
            for (int j = -k; j <= k; ++j)
                if (std::hypot(float(i), float(j)) * bay < reach)
                    c.box({i * bay, j * bay, sill * .5f - .1f}, {.38f, .38f, sill}, cement, .03f);
        }
        // Falling water reads as faint vertical threads under the packing.
        CurveSet rain;
        rain.name = "Rain zone";
        rain.part = pool;
        rain.material = finish("falling_water", {.34f, .37f, .38f}, .3f, .2f, 0, B::LimeMortar);
        for (int i = 0; i < 9000; ++i) {
            Rng r(seed.child("rain", i));
            float d = (reach + .6f) * std::sqrt(r.uniform()), th = r.uniform() * kTwoPi;
            float top = r.range(level + .4f, sill), len = r.range(.25f, 1.1f), g = r.range(-.7f, .7f);
            Vec3 p = radial(th) * d + Z * top;
            rain.add_strand({p, p - Z * std::min(len, top - level)}, {.0016f, .0024f}, g);
        }
        asset.curves.push_back(std::move(rain));
    }

    void interior() {
        const float size = 1.5f;
        float lo = sill + .26f, deck = lo + 1.65f;
        Prototype fill;
        fill.name = "Film fill pack";
        Rig f{&fill.meshes.emplace_back(), packing};
        f.box({0, 0, .78f}, {size - .1f, size - .1f, 1.5f}, dark);
        for (int i = 0; i < 24; ++i) {
            float u = size * ((i + .5f) / 24 - .5f), k = (i % 2 ? 1.f : -1.f) * .012f;
            f.box({u, k, .76f}, {.012f, size - .03f, 1.52f}, pvc);
        }
        Prototype drift;
        drift.name = "Drift eliminator tray";
        Rig e{&drift.meshes.emplace_back(), packing};
        for (int i = 0; i < 16; ++i) {
            float u = size * ((i + .5f) / 16 - .5f);
            e.local(at(u, 0, .06f) * Mat4::rotation_y(.62f)).box({}, {.012f, size - .06f, .15f}, blade);
            e.local(at(u, 0, .18f) * Mat4::rotation_y(-.62f)).box({}, {.012f, size - .06f, .15f}, blade);
        }
        for (float s : {-1.f, 1.f})
            e.box({0, s * (size * .5f - .025f), .12f}, {size - .02f, .04f, .27f}, frame);
        auto packs = repeated(std::move(fill)), trays = repeated(std::move(drift));
        float reach = shell(deck) - thick(deck);
        int n = int(reach / size) + 1;
        for (int i = -n; i < n; ++i)
            for (int j = -n; j < n; ++j) {
                Vec3 c{(i + .5f) * size, (j + .5f) * size, 0};
                float far = std::hypot(std::abs(c.x) + size * .5f, std::abs(c.y) + size * .5f);
                Rng r(seed.child("pack", uint64_t(i + 512) * 1024 + (j + 512)));
                InstanceState st;
                float tone = r.range(.72f, 1.18f), sag = r.range(-.02f, .02f);
                st.tint_scale = Vec3(tone);
                st.nir_scale = tone;
                st.moisture = .35f;
                if (far < reach + .5f) packs.add(at(c.x, c.y, lo + sag), st);
                if (far < shell(deck + 1.3f) - .3f && std::min(std::abs(c.x), std::abs(c.y)) > 1.f)
                    trays.add(at(c.x, c.y, deck + 1.2f + sag) * turn((i + j) % 2 ? kHalfPi : 0), st);
            }
        asset.instances.push_back(std::move(packs));
        asset.instances.push_back(std::move(trays));
        // Crossed hot-water flumes feed the spray laterals below the trays.
        auto a = group("Distribution flumes", packing);
        float half = shell(deck + 1.6f) - .25f;
        for (float quarter : {0.f, kHalfPi}) {
            auto h = a.local(turn(quarter));
            for (float s : {-1.f, 1.f})
                h.box({0, s * .82f, deck + 1.05f}, {2 * half, .18f, 1.5f}, cement, .02f);
            h.box({0, 0, deck + .42f}, {2 * half, 1.6f, .2f}, wet);
            h.box({0, .55f, deck + 1.83f}, {2 * half, .62f, .05f}, dull);
            for (float u = -half + 1.2f; u < half; u += 2.4f)
                for (float s : {-1.f, 1.f})
                    if (std::abs(u) > 1.3f)
                        h.tube({u, s * .9f, deck + .7f}, {u, s * 2.6f, deck + .7f}, .11f, pvc, 10);
        }
        a.drum(1.35f, 1.35f, .05f, deck + 1.7f, cement, 48);
        a.pipe(1.18f, 1.42f, deck + 1.2f, deck + 2.1f, cast, 48);
    }

    void lights() {
        auto a = group("Crown guardrail", crown);
        float z = H - 1.05f, in = shell(z), out = in + 1.18f;
        int posts = std::max(48, int(kTwoPi * out / 1.5f));
        for (int i = 0; i < posts; ++i) {
            float t0 = kTwoPi * i / posts, t1 = kTwoPi * (i + 1) / posts;
            if (hash_float(uint32_t(i * 53 + 11)) < .3f * env.wind_damage) continue;
            Vec3 p = radial(t0) * out + Z * z, q = radial(t1) * out + Z * z;
            a.tube(p, p + Z * 1.12f, .028f, dull, 8);
            for (float k : {.58f, 1.1f}) a.tube(p + Z * k, q + Z * k, .025f, dull, 8);
        }
        auto b = group("Aviation obstruction beacons", beacon);
        int count = std::clamp(int(params.get_float("beacons", 8)), 0, 16);
        for (int i = 0; i < count; ++i) {
            auto s = b.local(turn(kTwoPi * (i + .27f) / count) * at(out - .2f, 0, z));
            // Outrigger bracket holds the lamp clear of the rail and the plume.
            s.box({.62f, 0, .06f}, {1.5f, .1f, .12f}, dull);
            s.beam({.1f, 0, -.3f}, {1.2f, 0, .02f}, .06f, .06f, dull);
            s.box({1.1f, 0, .13f}, {.72f, .72f, .04f}, dull, .008f);
            s.tube({1.1f, 0, .1f}, {1.1f, 0, 1.2f}, .055f, dull, 12);
            s.box({1.1f, 0, .72f}, {.3f, .24f, .4f}, yellow, .02f);
            auto lamp = s.local(at(1.1f, 0, 1.2f));
            lamp.drum(.24f, .24f, 0, .09f, frame, 20);
            lamp.drum(.2f, .205f, .09f, .38f, signal, 20);
            lamp.drum(.205f, .12f, .38f, .47f, signal, 20);
            lamp.drum(.235f, .235f, .21f, .235f, frame, 20);
            for (int k = 0; k < 6; ++k) {
                Vec3 e = radial(k * kTwoPi / 6) * .235f;
                lamp.tube(e + Z * .05f, e * .8f + Z * .52f, .011f, dull, 6);
            }
            lamp.tube(Z * .47f, Z * 1.05f, .012f, frame, 6);
        }
        for (int i = 0; i < 12; ++i) {
            Vec3 p = on(kTwoPi * (i + .5f) / 12, H) - radial(kTwoPi * (i + .5f) / 12) * .1f;
            b.tube(p, p + Z * 1.9f, .018f, dull, 6);
        }
    }

    void climb() {
        const float th = deg_to_rad(97);
        auto a = group("Meridional ladder", access);
        float door = sill + 2.1f, z = door;
        // Rungs track the generator of the shell, so the run leans both ways.
        auto rung = [&](float h, float side, float off) {
            return on(th, h, off) + cross(Z, radial(th)) * side;
        };
        for (; z < H - 1.1f; z += 1.2f) {
            float hi = std::min(z + 1.2f, H - .2f);
            for (float s : {-1.f, 1.f}) {
                a.beam(rung(z, s * .27f, .34f), rung(hi, s * .27f, .34f), .03f, .075f, dull);
                a.beam(rung(z, s * .27f, -.02f), rung(z, s * .27f, .34f), .05f, .05f, dull);
            }
            for (int k = 0; k < 4; ++k)
                a.tube(rung(z + k * .3f, -.27f, .34f), rung(z + k * .3f, .27f, .34f), .015f, dull, 6);
            if (z < door + 2) continue;
            auto hoop = [&](float t, float h) {
                float r = kPi * (t - .5f) * 1.1f;
                return rung(h, .42f * std::sin(r), .66f + .42f * std::cos(r));
            };
            for (int k = 0; k < 8; ++k) a.beam(hoop(k / 8.f, z), hoop((k + 1) / 8.f, z), .01f, .06f, dull);
            for (int k = 0; k <= 4; ++k) a.beam(hoop(k / 4.f, z), hoop(k / 4.f, hi), .04f, .02f, dull);
        }
        for (float h : {door + 11.4f, door + 22.8f, door + 34.2f}) {
            if (h > H - 5) break;
            auto p = a.local(turn(th - kHalfPi) * at(0, shell(h), h));
            grating(p, {1.05f, .62f, 0}, {1.3f, 1.24f}, dull);
            rail(p, {{.45f, 1.24f, 0}, {1.7f, 1.24f, 0}, {1.7f, .1f, 0}}, yellow, 1.2f);
            for (float s : {.5f, 1.6f}) p.beam({s, 0, -1.0f}, {s, 1.15f, -.1f}, .07f, .07f, frame);
        }
        a.tube(rung(door, .62f, .1f), rung(H - .8f, .62f, .1f), .035f, dull, 8);
        for (float h = door; h < H - 2; h += 6)
            a.tube(rung(h, .62f, .1f), rung(std::min(h + 6, H - .8f), .62f, .1f), .035f, zinc, 8);

        // Scissor stair to the distribution door just above the lintel.
        float y0 = R + 2.75f, wall = shell(door - .15f);
        auto s = a.local(turn(th - kHalfPi));
        auto landing = s.local(at(0, 0, door - .15f));
        grating(landing, {0, (wall + y0 + .75f) * .5f, 0}, {2.4f, y0 + .75f - wall}, dull);
        float mid = (door - .15f) * .5f;
        flight(s, {-5.4f, y0 + 1.75f, .1f}, {-1.2f, y0 + 1.75f, mid}, 1, frame, yellow);
        grating(s, {-.35f, y0 + 1.2f, mid}, {1.7f, 2.1f}, dull);
        flight(s, {-1.2f, y0 + .55f, mid}, {-5.0f, y0 + .55f, door - .15f}, 1, frame, yellow);
        grating(s, {-5.75f, y0 + .1f, door - .15f}, {1.5f, 1.95f}, dull);
        grating(s, {-3.1f, y0 - .42f, door - .15f}, {3.9f, .92f}, dull);
        rail(s, {{-1.15f, y0 + .06f, door - .15f}, {-5.f, y0 + .06f, door - .15f}}, yellow);
        rail(s,
             {{-5.f, y0 + 1.1f, door - .15f},
              {-6.5f, y0 + 1.1f, door - .15f},
              {-6.5f, y0 - .87f, door - .15f},
              {-1.2f, y0 - .87f, door - .15f}},
             yellow);
        rail(landing, {{-1.15f, y0 + .75f, 0}, {1.2f, y0 + .75f, 0}, {1.2f, wall + .1f, 0}}, yellow);
        rail(s, {{.5f, y0 + .15f, mid}, {.5f, y0 + 2.25f, mid}, {-1.2f, y0 + 2.25f, mid}}, yellow);
        for (float x : {-6.4f, -5.1f, -1.15f, .45f, 1.15f})
            for (float y : {y0 + .1f, y0 + 2.2f}) {
                bool low = x > -1.2f && x < .5f;
                if (y > y0 + 1 && !low) continue;
                float top = y > y0 + 1 ? mid : door - .2f;
                s.box({x, y, top * .5f - .1f}, {.14f, .14f, top + .2f}, frame);
                s.as(apron).box({x, y, -.12f}, {.55f, .55f, .62f}, cement, .03f);
            }
        auto d = s.local(at(0, wall, door - .15f));
        d.box({0, .1f, 1.12f}, {1.35f, .5f, 2.4f}, cast, .02f);
        d.box({0, .32f, 1.06f}, {1.02f, .1f, 2.08f}, main, .01f);
        d.box({.38f, .39f, 1.f}, {.05f, .05f, .18f}, dull);
    }

    // Twin circulating mains rise through the intake and turn up the riser.
    void mains() {
        auto a = group("Circulating water mains", piping, turn(deg_to_rad(158)));
        for (float s : {-1.f, 1.f}) {
            auto p = a.local(at(0, s * 1.35f, 0));
            float far = R + 9.6f, z = 1.95f;
            p.sweep({{1.1f, 0, z},
                     {R - 4, 0, z},
                     {far - 1.6f, 0, z},
                     {far - .3f, 0, z - .55f},
                     {far + .1f, 0, z - 1.8f},
                     {far + .1f, 0, -1.f}},
                    .74f, main, 32);
            for (float x = R + 3.1f; x < far - 1; x += 2.6f) {
                p.box({x, 0, .45f}, {.55f, 1.5f, 1.7f}, cement, .05f);
                p.tube({x - .12f, 0, z}, {x + .12f, 0, z}, .79f, dull, 32);
            }
            for (float x : {R + 4.35f, R + 4.55f}) {
                p.tube({x, 0, z}, {x + .11f, 0, z}, .93f, main, 32);
                for (int k = 0; k < 20; ++k) {
                    Vec3 e = radial(k * kTwoPi / 20);
                    bolt(p, {x + .11f, e.x * .85f, z + e.y * .85f}, X, .036f);
                }
            }
            p.box({far + .1f, 0, .05f}, {2.3f, 2.3f, .55f}, cement, .06f);
        }
    }

    // Screened outlet sump with vertical-shaft return pumps.
    void forebay() {
        auto a = group("Return pump forebay", basin, turn(deg_to_rad(48)));
        float x0 = poolR + .1f, len = 6.2f, w = 7.4f;
        for (float s : {-1.f, 1.f}) a.box({x0 + len * .5f, s * w * .5f, .1f}, {len, .35f, 1.7f}, cement, .03f);
        a.box({x0 + len, 0, .1f}, {.35f, w + .35f, 1.7f}, cement, .03f);
        a.box({x0 + len * .5f, 0, -.2f}, {len, w, .5f}, wet);
        a.as(pool).box({x0 + len * .5f, 0, level - .08f}, {len - .2f, w - .3f, .16f}, liquid);
        a.part = piping;
        for (int i = 0; i < 26; ++i)
            a.local(at(x0 + .8f, (i - 12.5f) * .27f, .8f) * Mat4::rotation_y(.16f))
                .box({}, {.05f, .02f, 1.7f}, frame);
        a.box({x0 + 1, 0, 1.6f}, {.2f, w, .16f}, frame);
        a.box({x0 + len - 1.75f, 0, .99f}, {3.4f, w + .2f, .14f}, cement, .02f);
        for (float s : {-1.f, 0.f, 1.f}) {
            auto p = a.local(at(x0 + len - 2, s * 2.35f, 1.06f));
            p.drum(.62f, .62f, 0, .09f, frame, 28);
            p.drum(.38f, .36f, .09f, .95f, main, 28);
            p.drum(.52f, .52f, .92f, 1.02f, main, 28);
            p.drum(.42f, .42f, 1.02f, 2.25f, motor, 28);
            for (int k = 0; k < 18; ++k)
                p.local(turn(k * kTwoPi / 18)).box({.44f, 0, 1.64f}, {.07f, .016f, 1.05f}, motor);
            p.drum(.47f, .4f, 2.25f, 2.42f, motor, 28);
            p.box({0, .5f, 1.6f}, {.3f, .2f, .34f}, dull, .02f);
            for (int k = 0; k < 8; ++k) bolt(p, radial(k * kTwoPi / 8) * .54f + Z * .09f, Z, .03f);
            p.sweep({{.3f, 0, .5f}, {1.5f, 0, .5f}, {2.5f, 0, .32f}, {3, 0, -.4f}, {3.05f, 0, -1.4f}}, .27f,
                    main, 20);
            p.tube({1.35f, 0, .5f}, {1.62f, 0, .5f}, .4f, dull, 24);
            p.tube({1.48f, 0, .5f}, {1.48f, 0, 1.2f}, .05f, dull, 10);
            p.local(at(1.48f, 0, 1.2f)).pipe(.2f, .235f, 0, .04f, yellow, 20);
        }
        rail(a, {{x0 + .3f, -w * .5f, .95f}, {x0 + len, -w * .5f, .95f}, {x0 + len, -w * .2f, .95f}}, yellow);
        rail(a, {{x0 + .3f, w * .5f, .95f}, {x0 + len, w * .5f, .95f}}, yellow);
    }

    void ground() {
        auto a = group("Apron bays", apron);
        float r0 = poolR + .35f, r1 = r0 + 4.3f, mid = (r0 + r1) * .5f;
        a.lathe({{r1 - .03f, -.5f}, {r1 - .03f, .055f}, {r0, .055f}}, 192, frame);
        int bays = std::clamp(int(std::lround(kTwoPi * mid / 4.1f)), 16, 96);
        for (int i = 0; i < bays; ++i) {
            float a0 = kTwoPi * i / bays, a1 = kTwoPi * (i + 1) / bays, gap = .009f / mid * 2;
            for (int k = 0; k < 2; ++k) {
                float tone = (hash_float(uint32_t(i * 37 + k * 211 + 3) ^ uint32_t(seed.value)) - .5f) * .8f;
                float lo = k ? mid + .009f : r0, hi = k ? r1 : mid - .009f;
                a.lathe({{hi, -.5f},
                         {hi, .075f - .03f * k},
                         {hi - .02f, .09f - .03f * k},
                         {lo + .02f, .09f - .02f * k},
                         {lo, .08f - .02f * k}},
                        5, paving, a0 + gap, a1 - gap, tone);
            }
        }
        if (snowDepth > .03f)
            a.as(snowPart).lathe({{r1, .06f},
                                  {r1 - .1f, .06f + .1f * snowDepth},
                                  {r0 + .5f, .09f + .1f * snowDepth},
                                  {r0, .09f + .2f * snowDepth}},
                                 192, snow);
        // Patrol road with a ragged stone shoulder feathered into the turf.
        auto g = group("Service track", aggregate);
        Mesh& m = *g.mesh;
        m.default_part = aggregate;
        m.default_material = gravelMat;
        constexpr int n = 720, rings = 14;
        float width = 5.2f;
        for (int j = 0; j <= rings; ++j)
            for (int i = 0; i <= n; ++i) {
                float th = i == n ? 0 : kTwoPi * i / n, t = float(j) / rings;
                Vec3 e = radial(th);
                float edge = width + .5f * fbm(e * 26.f, 3) + .32f * gradient_noise(e * 95.f);
                float r = r1 - .06f + edge * t;
                Vec3 p = e * r;
                float rut = std::exp(-std::pow((std::abs(r - r1 - 2.3f) - .85f) / .26f, 2.f));
                p.z = .03f - .055f * std::pow(t, 6.f) - .012f * rut + .006f * gradient_noise(p * 4);
                SurfaceAttrs s;
                s.color_jitter =
                    clampf(.6f * rut + .6f * fbm(p * .7f, 3) - .3f * smoothstep(.8f, 1.f, t), -1, 1);
                m.positions.push_back(p);
                m.uvs.push_back({p.x, p.y});
                m.attrs.push_back(s);
                if (i == n || j == rings) continue;
                uint32_t b = m.positions.size() - 1, c = b + n + 1;
                m.indices.insert(m.indices.end(), {b, c, c + 1, b, c + 1, b + 1});
                auto top = t > .78f || t < .06f ? gravelMat : mat_id(B::AsphaltWeathered);
                m.face_materials.insert(m.face_materials.end(), 2, top);
            }
        prepareScatter();
        for (int i = 0; i < 48; ++i) {
            float a0 = kTwoPi * i / 48, a1 = kTwoPi * (i + 1) / 48;
            strew(("rim" + std::to_string(i)).c_str(), radial(a0) * (r1 + .1f), radial(a1) * (r1 + .1f), .16f,
                  24, .16f);
            strew(("edge" + std::to_string(i)).c_str(), radial(a0) * (r1 + width), radial(a1) * (r1 + width),
                  .55f, 34, .55f);
        }
        CutoutVolume pad;
        pad.half_extents = {r1 + width, r1 + width, 2};
        pad.surface_material = mat_id(B::MossLichen);
        pad.blend_width = 7;
        asset.cutouts.push_back(pad);
        auto& t = asset.terrain_hint;
        t.patch_radius = std::max(70.f, r1 + 34);
        t.slope_deg = .8f;
        t.relief_amplitude = .5f;
        t.ground_material = mat_id(B::MossLichen);
        t.accent_material = mat_id(B::MossLichen);
        t.accent_radius = r1 + 6;
        t.grass_density = .12f;
        t.preferred_camera_dist = 2.4f * H;
        t.preferred_target_z = .46f * H;
    }

    void build() {
        surface(false);
        surface(true);
        edges();
        columns();
        pit();
        interior();
        lights();
        climb();
        mains();
        forebay();
        ground();
        double area = 0;
        for (float z = sill; z < H; z += 1) area += kTwoPi * shell(z) * thick(z);
        asset.estimated_mass_kg =
            2400.0 * (area + kPi * poolR * poolR * .6 + pairs * 2 * 3.4) + 998.0 * kPi * poolR * poolR * level;
        wrap();
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "hyperbolic_cooling_tower";
    out.category = "structure.energy";
    Tower(out, seed, env, params).build();
    return true;
}
}  // namespace

SIERRA_DEFINE_ASSET("hyperbolic_cooling_tower", "structure.energy",
                    "Natural-draft concrete cooling tower with V-strut intake, basin, fill pack and beacons",
                    generate_asset)
