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

struct Chimney : Site {
    using Site::Site;
    float H = clampf(params.get_float("height", 42), 24, 120);
    float r0 = clampf(params.get_float("base_diameter", 4.7f) * .5f, .04f * H, .09f * H);
    float r1 = clampf(params.get_float("top_diameter", 2.75f) * .5f, .45f * r0, r0);
    int stripes = std::clamp(int(params.get_float("stripes", 7)), 0, 11);
    float foot = 2.15f, bandH = clampf(.057f * H, 1.6f, 6);
    float ladderAt = deg_to_rad(78);

    float radius(float z) const {
        float t = saturate((z - foot) / (H - foot));
        return lerpf(r0, r1, t) + .11f * (r0 - r1) * t * (t - 1);
    }
    float slope(float z) const { return (radius(z + .2f) - radius(z - .2f)) / .4f; }

    PartId shaft = asset.register_part("Tapered concrete flue", "structure.chimney");
    PartId plinth = asset.register_part("Octagonal plinth", "structure.foundation");
    PartId deck = asset.register_part("Sampling platforms", "structure.platform");
    PartId access = asset.register_part("Caged ladder", "building.ladder");
    PartId breech = asset.register_part("Breeching duct", "infrastructure.duct");
    PartId fan = asset.register_part("Induced draft fan", "infrastructure.fan");
    PartId lights = asset.register_part("Obstruction lighting", "infrastructure.beacon");
    PartId pad = asset.register_part("Site slab", "ground.pavement");

    MaterialId skin = masonry("board_marked_shaft", B::CastConcrete, D::LimeMortar, .13f, .84f);
    MaterialId liner = finish("sooted_liner", {.024f, .021f, .018f}, .03f, .9f, .1f, B::RustedSteel);
    MaterialId duct = finish("heat_faded_aluminium_paint", {.25f, .245f, .23f}, .28f, .5f, .3f);
    MaterialId rib = finish("oxide_primed_stiffener", {.13f, .05f, .032f}, .18f, .7f, 0);
    MaterialId steel = finish("grey_deck_paint", {.16f, .175f, .18f}, .19f, .5f);
    MaterialId blue = finish("motor_blue", {.035f, .08f, .16f}, .13f, .4f);
    MaterialId red = finish("signal_red_lens", {.45f, .017f, .012f}, .5f, .16f);
    MaterialId canvas =
        finish("fluoropolymer_bellows", {.05f, .042f, .036f}, .07f, .78f, 0, B::AsphaltWeathered);
    MaterialId copper = finish("tarnished_copper", {.09f, .1f, .075f}, .13f, .6f, .3f);

    void surface() {
        auto a = group("Shaft", shaft);
        Mesh& m = *a.mesh;
        m.default_material = skin;
        m.default_part = shaft;
        const float lift = 1.22f;
        int lifts = std::max(12, int(std::lround((H - foot) / lift)));
        constexpr int panels = 18, sub = 14;
        float lowest = H - .35f - stripes * bandH;
        const std::array<float, 7> dv = {0, .03f, .2f, .4f, .6f, .8f, .97f};
        std::vector<float> zs;
        for (int j = 0; j < lifts; ++j)
            for (float d : dv) zs.push_back(foot + (j + d) * (H - foot) / lifts);
        // Two rows straddle each paint edge so the bands cut off cleanly.
        for (int k = 0; k <= stripes && stripes; ++k)
            for (float e : {-.012f, .012f}) {
                float z = lowest + k * bandH + e;
                if (z > foot && z < H) zs.push_back(z);
            }
        zs.push_back(H);
        std::sort(zs.begin(), zs.end());
        Vec3 shift = Rng(seed.child("pour")).unit_sphere() * 41;
        uint32_t key = uint32_t(seed.child("panel").value);
        constexpr int nx = panels * sub;
        for (size_t j = 0; j < zs.size(); ++j)
            for (int i = 0; i <= nx; ++i) {
                float z = zs[j], th = i == nx ? 0 : kTwoPi * i / nx;
                Vec3 e = radial(th), n = normalize(e - Z * slope(z)), p = e * radius(z) + Z * z;
                float v = (z - foot) / (H - foot) * lifts;
                int row = std::min(lifts - 1, int(v + 1e-3f)), col = (i % nx) / sub;
                float pv = v - row;
                float seam = std::max(.85f * float(pv < .025f || pv > .975f), .5f * float(i % sub == 0));
                float pour = hash_float(key + row * 7919) - .5f;
                float board = hash_float(key + row * 7919 + (col + 1) * 104729) - .5f;
                float fall = H - z;
                Vec3 q = shift + e * 6.f;
                float rill =
                    gradient_noise(q * 2.3f + Z * (z * .08f)) + .6f * gradient_noise(q * 6.5f + Z * (z * .17f));
                float run = smoothstep(-.05f, .6f, rill) * (.35f + .65f * std::exp(-fall / 12));
                float cap = std::exp(-fall / 1.5f) + .4f * std::exp(-(z - foot) / 1.2f);
                float cloud = fbm(p * .42f + shift, 4);
                // Prevailing-wind side carries most of the downwashed soot.
                float lee = saturate(.45f + .55f * dot(e, normalize(Vec3{.8f, -.6f, 0})));
                float grime = saturate(wear * (.75f * run + .85f * cap + .42f * lee * std::exp(-fall / 6)));
                float tone = 1 + .12f * pour + .1f * board + .22f * cloud;
                tone *= 1 - seam * (.17f + .15f * wear);
                Vec3 rgb = Vec3{.262f, .249f, .22f} * tone;
                float nir = .285f * tone;
                if (stripes && z > lowest && z < H - .35f) {
                    int k = int((z - lowest) / bandH);
                    bool crimson = (stripes - 1 - k) % 2 == 0;
                    float fade = .5f + .5f * gradient_noise(p * .3f + shift);
                    Vec3 paint = crimson ? lerp({.40f, .042f, .024f}, {.42f, .11f, .078f}, wear * fade)
                                         : lerp({.64f, .63f, .6f}, {.53f, .51f, .46f}, wear * fade);
                    float pn = crimson ? .5f : .62f;
                    // Coating lets go along pour joints and in ragged scabs.
                    float scab = gradient_noise(p * 2.6f + shift) + .55f * gradient_noise(p * 7.7f - shift) +
                                 .28f * seam;
                    float gone = smoothstep(.74f - .42f * wear, .9f - .42f * wear, scab);
                    float shade = (1 + .06f * board + .08f * cloud) * (1 - .12f * seam);
                    rgb = lerp(paint * shade, rgb, gone);
                    nir = lerpf(pn * shade, nir, gone);
                }
                rgb = lerp(rgb, {.062f, .055f, .046f}, .78f * grime);
                nir = lerpf(nir, .075f, .78f * grime);
                float char_ = saturate(env.burn_severity * smoothstep(12, 0, z + 4 * cloud));
                rgb = lerp(rgb, {.022f, .02f, .018f}, .9f * char_);
                nir = lerpf(nir, .026f, .9f * char_);
                SurfaceAttrs s;
                s.wear = wear * (.1f + .25f * grime);
                s.moisture = .3f * env.moisture * std::exp(-(z - foot) / 1.5f);
                m.positions.push_back(p - n * (.006f * seam));
                m.normals.push_back(n);
                m.uvs.push_back({th * r0, z});
                m.vertex_albedo.emplace_back(rgb, nir);
                m.attrs.push_back(s);
                if (i == nx || j + 1 == zs.size()) continue;
                uint32_t b = m.positions.size() - 1, c = b + nx + 1;
                m.indices.insert(m.indices.end(), {b, b + 1, c + 1, b, c + 1, c});
            }
        geom_ops::compute_tangents(m);
    }

    void crown() {
        auto a = group("Crown and flue liner", shaft);
        float r = radius(H);
        // Corbelled cap sheds acid condensate clear of the concrete.
        a.lathe({{r - .02f, H - .62f},
                 {r + .13f, H - .42f},
                 {r + .13f, H - .05f},
                 {r + .09f, H},
                 {r - .3f, H + .03f},
                 {r - .3f, H - 5}},
                96, cement);
        a.lathe({{r - .33f, H - .4f}, {r - .33f, H + .62f}, {r - .37f, H + .62f}, {r - .37f, H - 9}}, 72,
                liner);
        a.lathe({{r - .3f, H + .36f}, {r - .3f, H + .44f}, {r - .35f, H + .44f}}, 72, steel);
        a.lathe({{r - .36f, H - 9}, {.01f, H - 9}}, 48, dark);
        a.lathe({{r + .2f, H + .1f}, {r - .32f, H + .34f}}, 72, steel);
        if (snowDepth > .03f)
            a.as(snowPart).lathe({{r + .2f, H + .11f},
                                  {r + .12f, H + .13f + .1f * snowDepth},
                                  {r - .31f, H + .35f + .05f * snowDepth}},
                                 72, snow);
        for (float z = foot + 4.6f; z < H - stripes * bandH - 1; z += 4.6f) {
            float q = radius(z);
            a.lathe({{q - .01f, z - .07f}, {q + .022f, z - .07f}, {q + .022f, z + .07f}, {q - .01f, z + .07f}},
                    72, wear > .3f ? rust : steel);
            for (float k : {.4f, 2.5f, 4.6f}) {
                auto lug = a.local(turn(k) * at(q + .05f, 0, z));
                lug.box({}, {.09f, .22f, .16f}, steel, .012f);
                bolt(lug, {.045f, 0, 0}, X, .03f);
            }
        }
        // Lightning protection: air terminals joined to two down conductors.
        a.part = lights;
        for (int i = 0; i < 6; ++i) {
            Vec3 e = radial(i * kTwoPi / 6 + .3f) * (r + .16f);
            a.tube(e + Z * (H - .5f), e + Z * (H + 1.9f), .013f, copper, 8);
            a.tube(e + Z * (H + 1.9f), e + Z * (H + 2.05f), .02f, copper, 8);
        }
        for (float th : {2.6f, 5.4f})
            for (float z = .2f; z < H - 1; z += 2.4f) {
                float hi = std::min(z + 2.4f, H - .5f);
                auto p = [&](float h) {
                    return radial(th) * ((h < foot ? r0 + 1.25f : radius(h)) + .03f) + Z * h;
                };
                if (z < foot) continue;
                a.beam(p(z), p(hi), .035f, .012f, copper);
                a.box(p(z), {.07f, .07f, .05f}, dull, .008f);
            }
    }

    void base() {
        auto a = group("Octagonal plinth", plinth, turn(kPi / 8));
        float s = r0 + 1.42f, c = 1 / std::cos(kPi / 8);
        auto oct = [&](std::vector<Vec2> prof, MaterialId mat, float tone = 0) {
            for (Vec2& p : prof) p.x *= c;
            // Flat facets: eight sectors, each with its own true normal.
            for (int i = 0; i < 8; ++i) {
                Mesh m;
                m.default_part = plinth;
                m.default_material = mat;
                Vec3 e0 = radial(i * kPi / 4), e1 = radial((i + 1) * kPi / 4);
                for (size_t k = 1; k < prof.size(); ++k) {
                    Vec2 p = prof[k - 1], q = prof[k];
                    constexpr int n = 12;
                    uint32_t b = m.positions.size();
                    for (int j = 0; j <= n; ++j) {
                        Vec3 e = lerp(e0, e1, float(j) / n);
                        m.positions.push_back(e * p.x + Z * p.y);
                        m.positions.push_back(e * q.x + Z * q.y);
                        if (!j) continue;
                        uint32_t v = b + 2 * j - 2;
                        m.indices.insert(m.indices.end(), {v, v + 2, v + 3, v, v + 3, v + 1});
                    }
                }
                Mesh flat = m;
                a.add(flat, {}, tone + (hash_float(uint32_t(i * 41 + 3)) - .5f) * .3f);
            }
        };
        oct({{s + .7f, -.9f}, {s + .7f, .22f}}, cement);
        oct({{s + .7f, .22f}, {s + .64f, .28f}, {s, .3f}}, cement);
        oct({{s, .3f}, {s, .98f}}, cast, -.1f);
        oct({{s, .98f}, {s - .03f, 1.0f}, {s, 1.02f}}, cement, -.5f);
        oct({{s, 1.02f}, {s, 1.68f}, {s - .09f, 1.77f}}, cast, .05f);
        oct({{s - .09f, 1.77f}, {r0 + .2f, foot - .16f}}, cement);
        a.lathe({{r0 + .24f, foot - .18f}, {r0 + .22f, foot - .02f}, {r0 - .05f, foot + .05f}}, 72, cast);
        if (snowDepth > .03f)
            oct({{s - .1f, 1.78f},
                 {s - .16f, 1.78f + .14f * snowDepth},
                 {r0 + .2f, foot - .14f + .16f * snowDepth}},
                snow);
        for (int i = 0; i < 8; ++i) {
            auto f = a.local(turn((i + .5f) * kPi / 4) * at(s, 0, 0));
            for (float y : {-.95f, .95f})
                for (float z : {.62f, 1.36f}) f.tube({-.02f, y, z}, {.006f, y, z}, .035f, frame, 12);
        }
        // Clean-out door with cast frame, facing the approach.
        auto d = a.local(turn(deg_to_rad(112) - kPi / 8) * at(radius(3.1f), 0, 3.05f));
        d.box({-.02f, 0, 0}, {.22f, 1.22f, 1.5f}, cast, .03f);
        d.box({.1f, 0, 0}, {.08f, .94f, 1.2f}, rib, .02f);
        d.box({.15f, 0, 0}, {.04f, .8f, 1.06f}, liner, .02f);
        for (float z : {-.4f, .4f}) d.box({.17f, -.4f, z}, {.06f, .28f, .09f}, steel, .01f);
        for (float z : {-.3f, .3f}) d.tube({.17f, .34f, z}, {.28f, .34f, z}, .025f, dull);
        for (int i = 0; i < 5; ++i)
            for (float y : {-.43f, .43f}) bolt(d, {.14f, y, -.5f + i * .25f}, X, .026f);
        d.box({.02f, 0, .96f}, {.42f, 1.5f, .06f}, steel, .01f);
    }

    void platform(float z, bool lamp) {
        auto a = group("Ring platform", deck, at(0, 0, z));
        float r = radius(z) + .04f, out = r + 1.18f;
        constexpr int n = 28;
        // Annular grating: concentric bearers with radial bars.
        for (int i = 0; i < 180; ++i)
            a.local(turn(i * kTwoPi / 180)).box({(r + out) * .5f, 0, 0}, {out - r, .012f, .034f}, dull);
        for (float q : {r + .05f, lerpf(r, out, .35f), lerpf(r, out, .7f)})
            a.lathe({{q + .006f, -.03f}, {q + .006f, .012f}, {q - .006f, .012f}, {q - .006f, -.03f}}, 72, dull);
        a.lathe({{out + .02f, -.17f},
                 {out + .02f, .13f},
                 {out - .01f, .13f},
                 {out - .01f, -.17f},
                 {out + .02f, -.17f}},
                72, steel);
        for (int i = 0; i < n; ++i) {
            float t0 = i * kTwoPi / n, t1 = (i + 1) * kTwoPi / n;
            Vec3 e = radial(t0) * out, g = radial(t1) * out;
            a.tube(e - Z * .1f, e + Z * 1.12f, .023f, yellow);
            for (float k : {.58f, 1.12f}) a.tube(e + Z * k, g + Z * k, .022f, yellow);
            if (i % 2) continue;
            Vec3 w = radial(t0);
            float low = radius(z - .95f);
            a.beam(w * (r - .05f) - Z * .1f, w * out - Z * .1f, .07f, .1f, steel);
            a.beam(w * (low - .02f) - Z * .95f, w * (out - .1f) - Z * .14f, .06f, .07f, steel);
            a.local(turn(t0) * at(low + .03f, 0, -.95f)).box({}, {.05f, .24f, .3f}, steel, .008f);
            for (float s : {-1.f, 1.f})
                bolt(a, w * (low + .055f) + cross(Z, w) * (s * .08f) - Z * .95f, w, .024f);
        }
        // Emission sampling ports with blind flanges and a hoist monorail.
        for (int i = 0; i < 4; ++i) {
            auto p = a.local(turn(i * kHalfPi + .5f));
            float q = radius(z + 1.3f);
            p.tube({q - .05f, 0, 1.3f}, {q + .3f, 0, 1.3f}, .085f, steel, 20);
            p.tube({q + .27f, 0, 1.3f}, {q + .345f, 0, 1.3f}, .16f, dull, 24);
            for (int k = 0; k < 8; ++k) {
                Vec3 e = radial(k * kTwoPi / 8) * .125f;
                bolt(p, {q + .345f, e.x, 1.3f + e.y}, X, .017f);
            }
            p.beam({q - .05f, 0, 2.2f}, {q + .95f, 0, 2.2f}, .07f, .12f, yellow);
            p.beam({q - .02f, 0, 1.75f}, {q + .6f, 0, 2.14f}, .05f, .06f, yellow);
        }
        if (snowDepth > .05f)
            a.as(snowPart).lathe(
                {{out - .03f, .02f}, {out - .08f, .02f + .08f * snowDepth}, {r, .02f + .13f * snowDepth}}, 72,
                snow);
        if (!lamp) return;
        a.part = lights;
        for (int i = 0; i < 4; ++i) {
            auto p = a.local(turn(i * kHalfPi + .95f) * at(out + .02f, 0, 0));
            p.tube({.05f, 0, .4f}, {.05f, 0, 1.45f}, .035f, dull, 12);
            p.box({.05f, 0, 1.0f}, {.16f, .3f, .4f}, steel, .02f);
            p.local(at(.05f, 0, 1.45f)).drum(.16f, .16f, 0, .08f, frame, 20);
            p.local(at(.05f, 0, 1.45f)).drum(.13f, .135f, .08f, .32f, red, 20);
            p.local(at(.05f, 0, 1.45f)).drum(.135f, .06f, .32f, .4f, red, 20);
        }
    }

    void climb(const std::vector<float>& stops) {
        auto a = group("Caged ladder", access);
        auto on = [&](float z, float side, float off) {
            Vec3 e = radial(ladderAt), t = cross(Z, e);
            return e * ((z < foot ? r0 + .2f : radius(z)) + off) + t * side + Z * z;
        };
        float lo = foot - .1f;
        for (float hi : stops) {
            int n = int((hi + 1.05f - lo) / .3f);
            for (int i = 0; i < n; ++i) {
                float z = lo + i * .3f;
                a.tube(on(z, -.23f, .3f), on(z, .23f, .3f), .013f, dull, 6);
                for (float s : {-.23f, .23f}) {
                    a.beam(on(z, s, .3f), on(z + .3f, s, .3f), .02f, .07f, dull);
                    if (i % 6 == 0) a.beam(on(z, s, -.02f), on(z, s, .3f), .05f, .05f, steel);
                }
            }
            auto hoop = [&](float t, float z) {
                float q = kPi * (t - .5f) * 1.12f;
                return on(z, .37f * std::sin(q), .62f + .37f * std::cos(q));
            };
            int hoops = std::max(1, int((hi - lo - 1.2f) / 1.f));
            for (int j = 0; j < hoops; ++j) {
                float z = lerpf(lo + 2.2f, hi + 1, float(j) / hoops),
                      up = lerpf(lo + 2.2f, hi + 1, float(j + 1) / hoops);
                if (z > hi - .25f && z < hi + .2f) continue;
                for (int k = 0; k < 10; ++k)
                    a.beam(hoop(k * .1f, z), hoop((k + 1) * .1f, z), .008f, .05f, dull);
                for (int k = 0; k <= 6; ++k) a.beam(hoop(k / 6.f, z), hoop(k / 6.f, up), .032f, .012f, dull);
            }
            lo = hi;
        }
        // Conduit serving the beacons shares the ladder brackets.
        for (float z = foot; z < stops.back(); z += 3)
            a.tube(on(z, .42f, .06f), on(std::min(z + 3, stops.back()), .42f, .06f), .028f, zinc, 10);
        a.box(on(foot + 1.6f, .62f, .1f), {.22f, .5f, .7f}, steel, .02f);
        // Short service stair up the plinth.
        auto s = a.local(turn(ladderAt));
        float edge = r0 + 1.42f;
        flight(s, {edge + 1.95f, 0, .3f}, {edge - .05f, 0, 1.78f}, .8f, steel, yellow);
    }

    void flueDuct() {
        auto a = group("Breeching duct", breech, turn(kPi));
        float z = 4.9f, w = 1.75f, h = 2.7f, x0 = radius(z) * .72f, x1 = r0 + 7.6f;
        a.box({x0 + .62f, 0, z}, {1.2f, w + .55f, h + .55f}, cast, .05f);
        auto run = [&](float lo, float hi, MaterialId mat) {
            a.box({(lo + hi) * .5f, 0, z}, {hi - lo, w, h}, mat, .02f);
        };
        run(x0, r0 + 1.45f, duct);
        for (int k = 0; k < 4; ++k)
            a.box({r0 + 1.53f + k * .1f, 0, z}, {.075f, w + (k % 2 ? .16f : .06f), h + (k % 2 ? .16f : .06f)},
                  canvas, .03f);
        run(r0 + 1.88f, x1, duct);
        for (float x = r0 + .95f; x < x1; x += .92f) {
            for (float s : {-1.f, 1.f}) {
                a.box({x, s * (w * .5f + .05f), z}, {.075f, .1f, h + .2f}, rib, .006f);
                a.box({x, 0, z + s * (h * .5f + .05f)}, {.075f, w + .2f, .1f}, rib, .006f);
            }
        }
        for (float x : {r0 + 1.4f, r0 + 1.95f})
            for (int i = 0; i < 11; ++i)
                for (float s : {-1.f, 1.f})
                    bolt(a, {x, s * (w * .5f + .1f), z - h * .5f + i * h / 10}, Y * s, .02f);
        drift(a, {(r0 + x1) * .5f + .6f, 0, z + h * .5f + .1f}, {x1 - r0 - 1.4f, w});
        // Inspection hatch and a damper spindle with its hand crank.
        a.box({r0 + 3.6f, -w * .5f - .06f, z - .2f}, {.72f, .1f, .9f}, steel, .02f);
        a.tube({r0 + 4.9f, -w * .5f - .5f, z}, {r0 + 4.9f, w * .5f + .4f, z}, .06f, dull, 14);
        a.box({r0 + 4.9f, -w * .5f - .45f, z - .3f}, {.08f, .06f, .75f}, yellow, .01f);
        // Trestles carry the duct on sliding shoes.
        for (float x : {r0 + 2.9f, r0 + 6.3f}) {
            float top = z - h * .5f - .12f;
            for (float s : {-1.f, 1.f}) {
                a.wide({x, s * 1.25f, .25f}, {x, s * .95f, top}, .2f, .2f, steel);
                a.as(plinth).box({x, s * 1.25f, 0}, {.65f, .65f, .7f}, cement, .04f);
                a.box({x, s * 1.25f, .37f}, {.36f, .36f, .03f}, dull);
                for (float u : {-.13f, .13f})
                    for (float v : {-.13f, .13f}) bolt(a, {x + u, s * 1.25f + v, .385f}, Z, .02f);
                a.beam({x, s * -1.2f, .7f}, {x, s * .97f, top - .15f}, .07f, .07f, steel);
            }
            a.wide({x, -1.15f, top}, {x, 1.15f, top}, .22f, .18f, steel);
        }
        // Induced draught fan: scroll casing, inlet box, shaft and motor.
        auto f = a.as(fan).local(at(x1 + 1.25f, 0, 0));
        f.as(plinth).box({.4f, .55f, .1f}, {4.6f, 5.f, 1.1f}, cement, .06f);
        Mesh m;
        m.default_part = fan;
        m.default_material = duct;
        constexpr int n = 72;
        for (float s : {-1.f, 1.f})
            for (int i = 0; i <= n; ++i) {
                float t = float(i) / n, th = -kHalfPi + t * kTwoPi * .93f, r = lerpf(1.25f, 2.15f, t);
                m.positions.push_back(Vec3{std::sin(th) * r, s * .75f, 2.55f + std::cos(th) * r});
            }
        for (int i = 0; i < n; ++i) {
            uint32_t b = i, c = i + n + 1;
            m.indices.insert(m.indices.end(), {b, b + 1, c + 1, b, c + 1, c});
        }
        m.double_sided = true;
        f.add(m);
        for (float s : {-1.f, 1.f}) {
            Mesh side;
            side.default_part = fan;
            side.default_material = duct;
            side.double_sided = true;
            side.positions.push_back({0, s * .75f, 2.55f});
            for (int i = 0; i <= n; ++i) side.positions.push_back(m.positions[i + (s > 0 ? n + 1 : 0)]);
            for (int i = 0; i < n; ++i)
                side.indices.insert(side.indices.end(), {0u, uint32_t(i + 1), uint32_t(i + 2)});
            f.add(side);
            f.aim({0, s * .74f, 2.55f}, {0, s * .85f, 2.55f}).drum(.98f, .95f, 0, .1f, steel, 40);
            for (int k = 0; k < 10; ++k) {
                float th = k * kTwoPi / 10;
                f.beam({std::sin(th) * .95f, s * .8f, 2.55f + std::cos(th) * .95f},
                       {std::sin(th) * 1.4f, s * .8f, 2.55f + std::cos(th) * 1.4f}, .05f, .07f, rib);
            }
        }
        f.box({-1.f, 0, 4.42f}, {2.3f, 1.5f, 1.5f}, duct, .02f);
        f.box({-1.3f, 0, 4.4f}, {.1f, 1.66f, 1.66f}, rib, .01f);
        f.beam({0, .8f, 2.55f}, {0, 3, 2.55f}, .12f, .12f, dull);
        f.box({0, 1.55f, 1.5f}, {.7f, .5f, 1.8f}, cement, .04f);
        f.tube({0, 1.35f, 2.55f}, {0, 1.75f, 2.55f}, .24f, blue, 24);
        f.tube({0, 2.f, 2.55f}, {0, 2.3f, 2.55f}, .33f, yellow, 24);
        f.box({0, 2.95f, 1.25f}, {1.2f, 1.5f, 1.3f}, cement, .04f);
        f.tube({0, 2.35f, 2.55f}, {0, 3.6f, 2.55f}, .56f, blue, 32);
        for (int k = 0; k < 24; ++k) {
            Vec3 e = radial(k * kTwoPi / 24) * .59f;
            f.box({e.x, 2.9f, 2.55f + e.y}, {.03f, 1.05f, .03f}, blue);
        }
        f.box({.55f, 2.9f, 2.9f}, {.3f, .42f, .4f}, steel, .02f);
    }

    void yard() {
        auto a = group("Site slab", pad);
        float half = r0 + 4.2f, west = -(r0 + 13.6f);
        slabs(a, {west, -half}, {half, half}, .06f, 3.1f, paving);
        prepareScatter();
        shoulder({west, -half}, {half, half}, 2.f);
        CutoutVolume cut;
        cut.center = {(west + half) * .5f, 0, 0};
        cut.half_extents = {(half - west) * .5f + 3.2f, half + 3.2f, 3};
        cut.blend_width = 5;
        asset.cutouts.push_back(cut);
        auto& t = asset.terrain_hint;
        t.patch_radius = 58;
        t.slope_deg = 1.2f;
        t.relief_amplitude = .5f;
        t.ground_material = mat_id(B::MossLichen);
        t.accent_material = mat_id(B::MossLichen);
        t.accent_radius = 17;
        t.grass_density = .3f;
        t.preferred_camera_dist = 2.3f * H;
        t.preferred_target_z = .55f * H;
    }

    void build() {
        surface();
        crown();
        base();
        std::vector<float> stops{foot + .29f * (H - foot), foot + .6f * (H - foot), H - 2.3f};
        for (float z : stops) platform(z, z > .5f * H);
        climb(stops);
        flueDuct();
        yard();
        double shell = 0;
        for (float z = foot; z < H; z += .5f) shell += .5 * kTwoPi * radius(z) * .26;
        asset.estimated_mass_kg = 2400.0 * (shell + 8 * .4142 * std::pow(r0 + 1.42, 2.0) * 2.6) + 38000;
        wrap();
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "industrial_smokestack_chimney";
    out.category = "structure.industrial";
    Chimney(out, seed, env, params).build();
    return true;
}
}  // namespace

SIERRA_DEFINE_ASSET(
    "industrial_smokestack_chimney", "structure.industrial",
    "Tapered concrete flue stack with aviation bands, sampling platforms, caged ladder and breeching duct",
    generate_asset)
