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

struct Conveyor : Clad {
    using Clad::Clad;
    float len = clampf(params.get_float("length", 24), 14, 60);
    float grade = deg_to_rad(clampf(params.get_float("slope_deg", 18), 6, 20));
    float wide = clampf(params.get_float("width", 2.6f), 2.1f, 4), tall = 2.35f;
    float run = len * std::cos(grade), rise = len * std::sin(grade);
    float z0 = 3.35f, x0 = -run * .5f - 2.2f;
    Mat4 slope = at(x0, 0, z0) * Mat4::rotation_y(-grade);  // Local X climbs the belt line.
    float headX = x0 + run, headZ = z0 + rise;

    PartId shell = asset.register_part("Corrugated gallery cladding", "building.wall");
    PartId top = asset.register_part("Gallery roof sheets", "building.roof");
    PartId steelwork = asset.register_part("Gallery trusses", "structure.truss");
    PartId trestle = asset.register_part("Trestle bents", "structure.support");
    PartId footing = asset.register_part("Pier footings", "structure.foundation");
    PartId belt = asset.register_part("Belt, idlers and drive", "infrastructure.conveyor");
    PartId head = asset.register_part("Head transfer house", "building.industrial");
    PartId tail = asset.register_part("Tail loading house", "building.industrial");
    PartId walkway = asset.register_part("Outside walkway", "building.stair");
    PartId windows = asset.register_part("Service windows", "building.glass");
    PartId chute = asset.register_part("Discharge chute", "infrastructure.chute");
    PartId spill = asset.register_part("Ash spillage", "ground.ash");
    PartId pad = asset.register_part("Hardstand", "ground.pavement");

    std::string style = params.get_string("cladding", "galvanized");
    MaterialId skin = style == "painted"
                          ? finish("faded_green_enamel", {.1f, .17f, .135f}, .26f, .52f)
                          : finish("oxidised_galvanised_sheet", {.225f, .242f, .243f}, .23f, .53f, .48f);
    MaterialId roofing = finish("roof_sheet_dusted", {.2f, .2f, .19f}, .2f, .62f, .35f);
    MaterialId patch = finish("rust_bloomed_sheet", {.19f, .105f, .06f}, .21f, .74f, .16f, B::RustedSteel);
    MaterialId steel = finish("grey_oxide_paint", {.115f, .13f, .132f}, .15f, .55f);
    MaterialId trim = finish("folded_flashing", {.15f, .162f, .165f}, .16f, .5f, .4f);
    MaterialId carcass = finish("belt_rubber", {.019f, .018f, .017f}, .03f, .74f, 0, B::AsphaltWeathered);
    MaterialId roller = finish("idler_red", {.19f, .035f, .022f}, .25f, .5f);
    MaterialId motor = finish("motor_blue", {.035f, .08f, .16f}, .13f, .4f);
    MaterialId ash = finish("coal_ash", {.088f, .084f, .078f}, .1f, .95f, 0, B::SierraSoil);
    MaterialId pane() {
        auto m = asset.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = "dust_filmed_glass";
        m.reflectance = Spectrum12::from_rgb_and_nir({.085f, .09f, .085f}, .09f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.33f, .37f, .34f}, .33f);
        m.roughness = .16f;
        return asset.custom_materials.register_material(m);
    }
    MaterialId glass = pane();

    float belly() const { return .55f; }  // Truss depth below the gallery floor.

    void gallery() {
        auto a = group("Inclined gallery", shell, slope);
        Profile p;
        p.pitch = .152f;
        p.depth = .027f;
        p.cover = .91f;
        p.lap = 9;
        float half = wide * .5f;
        for (int s : {-1, 1}) {
            // Reversing the +Y frame keeps the outdoor face on local -Y.
            auto w = a.local(at(len * .5f, 0, 0) * turn(s > 0 ? kPi : 0) * at(0, -half, 0));
            std::vector<Opening> holes;
            int count = std::max(3, int(len / 3.1f));
            float step = len / count;
            for (int i = 0; i < count; ++i) {
                float u = (i + .5f) * step - len * .5f;
                holes.push_back({u - .62f, u + .62f, 1.12f, 1.92f});
            }
            sheet(w, len, .02f, tall, skin, p, holes, 0, 1.5f);
            for (size_t i = 0; i < holes.size(); ++i)
                window(w.as(windows), holes[i], int(i) + (s > 0 ? 40 : 0));
            w.part = shell;
            for (float z : {.05f, tall - .05f}) w.box({0, -.045f, z}, {len, .05f, .15f}, trim, .006f);
            repairs(w, s);
            for (int i = 0; i <= count; ++i) {
                float u = i * step - len * .5f;
                w.box({clampf(u, -len * .5f + .05f, len * .5f - .05f), .07f, tall * .5f}, {.12f, .1f, tall},
                      steel);
            }
        }
        // Shallow duo-pitch roof with ribs running to the eaves.
        float pitch = .3f, eave = half + .2f, side = std::hypot(eave, eave * pitch);
        for (int s : {-1, 1}) {
            auto r = a.as(top).local(at(len * .5f, 0, 0) * turn(s > 0 ? kPi : 0) * at(0, -eave, tall + .03f) *
                                     Mat4::rotation_x(-kHalfPi + std::atan(pitch)));
            sheet(r, len + .3f, 0, side, roofing, p, {}, 0, 1.5f);
            r.box({0, .05f, side * .5f}, {len + .2f, .05f, side - .05f}, frame);
            if (snowDepth > .03f)
                r.as(snowPart).box({0, -.03f - .06f * snowDepth, side * .5f},
                                   {len + .25f, .13f * snowDepth, side}, snow, .02f);
        }
        auto cap = a.as(top).local(at(len * .5f, 0, tall + .03f + eave * pitch));
        for (float s : {-1.f, 1.f})
            cap.local(at(0, s * .14f, .01f) * Mat4::rotation_x(-s * std::atan(pitch)))
                .box({}, {len + .3f, .3f, .02f}, trim);
        for (float u = 2.4f; u < len - 1; u += 5.2f) {
            auto v = a.as(top).local(at(u, 0, tall + eave * pitch));
            v.box({0, 0, .2f}, {.9f, .5f, .3f}, trim, .02f);
            v.box({0, 0, .42f}, {1.1f, .85f, .05f}, trim, .015f);
        }
        a.box({len * .5f, 0, -.02f}, {len, wide - .2f, .05f}, frame);
        a.box({len * .5f, 0, 1.55f}, {len - .4f, .9f, .9f}, dark);
        chassis(a.as(steelwork));
        machinery(a.as(belt));
    }

    void window(const Rig& a, Opening h, int id) {
        surround(a.as(shell), h, trim, .07f, .06f);
        float w = h.u1 - h.u0, u = (h.u0 + h.u1) * .5f, z = (h.z0 + h.z1) * .5f;
        float broken = hash_float(uint32_t(id * 193 + 7));
        for (int k = 0; k < 3; ++k) {
            float x = h.u0 + w * (k + .5f) / 3;
            if (broken < .3f * env.wind_damage + .06f * wear && k == 1) continue;
            a.box({x, .015f, z}, {w / 3 - .03f, .008f, h.z1 - h.z0}, glass, 0,
                  hash_float(uint32_t(id * 31 + k)) - .5f);
        }
        for (int k = 1; k < 3; ++k) a.box({h.u0 + w * k / 3.f, .0f, z}, {.032f, .045f, h.z1 - h.z0}, steel);
        a.box({u, .0f, z}, {w, .04f, .028f}, steel);
    }

    // Replacement sheets and corroded lower laps break up the long wall.
    void repairs(const Rig& a, int side) {
        int n = int(len * .55f);
        for (int i = 0; i < n; ++i) {
            Rng r(seed.child("repair", uint64_t(i + 100 * (side + 1))));
            float u = r.range(-len * .5f + .6f, len * .5f - .6f), h = r.range(.18f, .62f),
                  w = r.range(.3f, .95f);
            if (!r.chance(.25f + .6f * wear)) continue;
            Mesh m = geom_ops::make_corrugated_sheet(w, h, .0135f, .152f, 0, int(w * 60), 6, patch, shell);
            for (auto& t : m.attrs) t.color_jitter = r.range(-.8f, .5f), t.wear = wear;
            a.add(m, at(u, -.016f - .0135f, .12f + h * .5f) * Mat4::rotation_x(kHalfPi), 0);
        }
    }

    void chassis(const Rig& a) {
        float half = wide * .5f - .06f, d = belly();
        int bays = std::max(6, 2 * int(len / 3.0f)), n = bays;
        float step = len / n;
        for (float s : {-1.f, 1.f}) {
            a.wide({0, s * half, -.13f}, {len, s * half, -.13f}, .22f, .16f, steel);
            a.wide({0, s * half, -.13f - d}, {len, s * half, -.13f - d}, .18f, .16f, steel);
            for (int i = 0; i <= n; ++i) {
                float u = i * step;
                a.beam({u, s * half, -.13f}, {u, s * half, -.13f - d}, .08f, .08f, steel);
                if (i < n) {
                    float lo = i % 2 ? -.13f : -.13f - d, hi = i % 2 ? -.13f - d : -.13f;
                    a.beam({u, s * half, lo}, {u + step, s * half, hi}, .07f, .07f, steel);
                }
                for (float z : {-.13f, -.13f - d}) {
                    a.box({u, s * (half + .045f), z}, {.34f, .012f, .22f}, steel, .002f);
                    for (float k : {-.11f, .11f}) bolt(a, {u + k, s * (half + .051f), z}, Y * s, .017f);
                }
            }
        }
        for (int i = 0; i <= n; ++i) {
            float u = i * step;
            a.beam({u, -half, -.13f - d}, {u, half, -.13f - d}, .08f, .1f, steel);
            if (i < n)
                a.beam({u, i % 2 ? half : -half, -.13f - d}, {u + step, i % 2 ? -half : half, -.13f - d}, .055f,
                       .055f, steel);
        }
        // Return strand and its flat idlers hang within the truss.
        for (float u = .8f; u < len - .4f; u += 2.6f)
            a.as(belt).tube({u, -.62f, -.42f}, {u, .62f, -.42f}, .066f, roller, 16);
        a.as(belt).box({len * .5f, 0, -.35f}, {len + 1.4f, 1.05f, .014f}, carcass);
        // Cable tray and sprinkler main clipped to the lower chord.
        for (float s : {-1.f, 1.f}) a.box({len * .5f, -half - .3f + s * .11f, -.3f}, {len, .008f, .07f}, dull);
        a.box({len * .5f, -half - .3f, -.33f}, {len, .22f, .008f}, dull);
        for (int k = 0; k < 4; ++k)
            a.tube({0, -half - .36f + k * .045f, -.31f}, {len, -half - .36f + k * .045f, -.31f}, .015f, rubber,
                   6);
        a.tube({0, half + .16f, -.55f}, {len, half + .16f, -.55f}, .05f, roller, 12);
    }

    void machinery(const Rig& a) {
        // The carrying strand shows at the open tail end.
        a.box({len * .5f - .6f, 0, .72f}, {len + 1.8f, .5f, .016f}, carcass);
        for (float s : {-1.f, 1.f})
            a.local(at(len * .5f - .6f, s * .42f, .8f) * Mat4::rotation_x(s * .52f))
                .box({}, {len + 1.8f, .42f, .016f}, carcass);
    }

    // Grated catwalk outside the +Y wall, stepped to stay level underfoot.
    void catwalk() {
        auto a = group("Outside catwalk", walkway, slope);
        float y = wide * .5f + .52f, w = .82f;
        float from = 2.05f, to = len - 1.35f / std::sin(grade);
        int n = int((to - from) / .42f);
        for (int i = 0; i < n; ++i) {
            float u = lerpf(from, to, (i + .5f) / n);
            auto t = a.local(at(u, y, .02f) * Mat4::rotation_y(grade));
            for (int k = 0; k < 7; ++k) t.box({(k - 3) * .058f, 0, 0}, {.01f, w, .034f}, dull);
            t.box({-.2f, 0, 0}, {.02f, w, .05f}, yellow);
        }
        for (float s : {-1.f, 1.f})
            a.beam({from, y + s * w * .5f, -.06f}, {to, y + s * w * .5f, -.06f}, .05f, .2f, steel);
        rail(a, {{from + 1.1f, y + w * .5f + .03f, .06f}, {to, y + w * .5f + .03f, .06f}}, yellow, 1.5f);
        int brackets = std::max(6, int((to - from) / 2));
        for (int i = 0; i <= brackets; ++i) {
            float u = lerpf(from, to, float(i) / brackets);
            a.beam({u, wide * .5f - .1f, -.16f}, {u, y + w * .5f, -.16f}, .07f, .1f, steel);
            a.beam({u, wide * .5f - .06f, -.68f}, {u, y + w * .3f, -.2f}, .06f, .06f, steel);
        }
        // Lower landing meets the flight that starts at the tail-house door.
        Vec3 low = slope.transform_point({from, y, .02f}), high = slope.transform_point({to, y, .02f});
        auto g = group("Catwalk landings", walkway);
        grating(g, {low.x - .1f, y + .56f, low.z}, {1.15f, 1.95f}, dull);
        rail(g,
             {{low.x + .47f, y + .5f, low.z},
              {low.x + .47f, y + 1.52f, low.z},
              {low.x - .67f, y + 1.52f, low.z}},
             yellow);
        rail(g, {{low.x - .67f, y + .45f, low.z}, {low.x - .67f, y - .41f, low.z}}, yellow);
        for (float e : {-.6f, .42f}) {
            g.box({low.x + e, y + 1.45f, low.z * .5f}, {.12f, .12f, low.z}, steel);
            g.as(footing).box({low.x + e, y + 1.45f, .02f}, {.5f, .5f, .5f}, cement, .03f);
        }
        flight(g, {x0 - .55f, y + 1.04f, 2.26f}, {low.x - .66f, y + 1.04f, low.z}, .85f, steel, yellow);
        float wall = headX - .45f, mid = (high.x + wall) * .5f, floor = headZ - 1.35f;
        grating(g, {mid, y, floor - .02f}, {wall - high.x + .2f, w}, dull);
        rail(g, {{high.x, y + w * .5f, floor}, {wall, y + w * .5f, floor}}, yellow);
        rail(g, {{high.x + .5f, y - w * .5f, floor}, {wall, y - w * .5f, floor}}, yellow);
    }

    void bent(float u, int index) {
        Vec3 q = slope.transform_point({u, 0, -.13f - belly() - .12f});
        auto a = group("Braced trestle bent", trestle, at(q.x, 0, 0));
        float zt = q.z - .12f, half = wide * .5f + .02f, splay = .105f * zt;
        float legs = .55f;
        auto foot = [&](float sx, float sy, float z) {
            float t = 1 - z / zt;
            return Vec3{sx * (legs + .06f * zt * t), sy * (half + splay * t), z};
        };
        for (float sx : {-1.f, 1.f})
            for (float sy : {-1.f, 1.f}) {
                Vec3 b = foot(sx, sy, .42f);
                a.wide(b, foot(sx, sy, zt), .24f, .24f, steel);
                a.as(footing).box({b.x, b.y, -.12f}, {1.5f, 1.5f, .5f}, cement, .05f);
                a.as(footing).box({b.x, b.y, .14f}, {.86f, .86f, .44f}, cast, .05f, sx * .2f);
                a.box({b.x, b.y, .385f}, {.5f, .5f, .05f}, mat_id(B::LimeMortar), .01f);
                a.box({b.x, b.y, .42f}, {.46f, .46f, .03f}, steel, .004f);
                for (float k : {-.17f, .17f})
                    for (float m : {-.17f, .17f}) bolt(a, {b.x + k, b.y + m, .435f}, Z, .032f);
            }
        int tiers = std::max(1, int(std::lround(zt / 2.7f)));
        for (int j = 0; j < tiers; ++j) {
            float lo = lerpf(.75f, zt - .1f, float(j) / tiers),
                  hi = lerpf(.75f, zt - .1f, float(j + 1) / tiers);
            for (float k : {-1.f, 1.f}) {
                a.beam(foot(k, -1, lo), foot(k, 1, hi), .08f, .08f, steel);
                a.beam(foot(k, 1, lo) + X * (k * .09f), foot(k, -1, hi) + X * (k * .09f), .08f, .08f, steel);
                a.beam(foot(-1, k, lo), foot(1, k, hi), .07f, .07f, steel);
                a.beam(foot(k, -1, hi), foot(k, 1, hi), .1f, .14f, steel);
                a.beam(foot(-1, k, hi), foot(1, k, hi), .1f, .12f, steel);
                Vec3 mid = (foot(k, -1, lo) + foot(k, 1, hi)) * .5f;
                a.box(mid + X * (k * .06f), {.016f, .34f, .34f}, steel, .003f);
                for (float s : {-1.f, 1.f}) {
                    a.box(foot(k, s, hi) + X * (k * .14f) - Y * (s * .12f), {.014f, .4f, .4f}, steel, .003f);
                    for (float w : {-.1f, .1f})
                        bolt(a, foot(k, s, hi) + X * (k * .147f) - Y * (s * .16f) + Z * w, X * k, .02f);
                }
            }
        }
        // Cap beam and wedge bearing follow the slope of the truss.
        for (float s : {-1.f, 1.f}) {
            a.wide({s * legs, -half - .25f, zt}, {s * legs, half + .25f, zt}, .26f, .2f, steel);
            float lift = slope.transform_point({u, 0, -.13f - belly() - .09f}).z + s * legs * std::tan(grade);
            for (float k : {-1.f, 1.f})
                a.box({s * legs, k * (half - .08f), (zt + .13f + lift) * .5f},
                      {.22f, .2f, std::max(.04f, lift - zt - .13f)}, steel, .006f);
        }
        if (index == 1)
            ladder(a.as(walkway).local(at(0, half + splay * .4f + .55f, 0) * turn(kPi)), .1f, zt + .3f, dull);
    }

    void house() {
        // Transfer tower: four braced legs, clad machine room, ridge louvre.
        float w = 5.2f, d = 5.0f, floor = headZ - 1.35f, h = 5.3f, cx = headX + w * .5f - .45f;
        auto a = group("Head transfer house", head, at(cx, 0, 0));
        Profile p;
        p.pitch = .152f;
        p.depth = .027f;
        p.cover = .91f;
        p.lap = 3.4f;
        float hx = w * .5f, hy = d * .5f, roofPitch = .2f;
        for (int k = 0; k < 4; ++k) {
            bool gable = k % 2;
            float span = gable ? d : w, off = gable ? hx : hy;
            auto f = a.local(turn(k * kHalfPi) * at(0, -off, 0));
            std::vector<Opening> holes;
            float lo = floor;
            if (k == 0 || k == 2) holes.push_back({-1.7f, .3f, floor + 2.3f, floor + 3.4f});
            if (k == 2) holes.push_back({1.1f, 2.0f, floor, floor + 2.12f});
            if (k == 1) holes.push_back({-1.1f, 1.1f, floor + 2.2f, floor + 3.5f});
            sheet(f, span, lo, floor + h, skin, p, holes, gable ? roofPitch : 0, 1.4f);
            f.box({0, -.045f, floor + .05f}, {span + .1f, .06f, .2f}, trim, .006f);
            for (float s : {-1.f, 1.f})
                f.box({s * (span * .5f - .02f), -.03f, floor + h * .5f}, {.2f, .09f, h}, trim, .008f);
            if (k == 0 || k == 2) {
                window(f.as(windows), holes[0], 80 + k);
                f.box({-.7f, .5f, floor + 2.85f}, {2.4f, .03f, 1.4f}, dark);
            }
            if (k == 1) {
                louvre(f, holes[0], steel, dark, .16f);
                surround(f, holes[0], trim, .1f);
            }
            if (k == 2) personnel(f, 1.55f, floor, motor, trim);
        }
        a.box({0, 0, floor + h * .5f}, {w - .5f, d - .5f, h - .2f}, dark);
        a.box({0, 0, floor - .06f}, {w, d, .1f}, dull);
        float eave = hy + .28f, side = std::hypot(eave, eave * roofPitch), zr = floor + h - .28f * roofPitch;
        for (int s : {-1, 1}) {
            auto r = a.as(top).local(turn(s > 0 ? kPi : 0) * at(0, -eave, zr + .03f) *
                                     Mat4::rotation_x(-kHalfPi + std::atan(roofPitch)));
            sheet(r, w + .5f, 0, side, roofing, p, {}, 0, 1.4f);
            r.box({0, .06f, side * .5f}, {w + .4f, .08f, side - .04f}, frame);
            if (snowDepth > .03f)
                r.as(snowPart).box({0, -.03f - .06f * snowDepth, side * .5f}, {w + .4f, .14f * snowDepth, side},
                                   snow, .02f);
            for (float e : {-1.f, 1.f})
                r.box({e * (hx + .23f), -.02f, side * .5f}, {.12f, .12f, side}, trim, .006f);
        }
        float ridgeZ = zr + eave * roofPitch;
        auto v = a.as(top).local(at(0, 0, ridgeZ));
        float lw = w * .72f;
        v.box({0, 0, .38f}, {lw, 1.f, .84f}, dark);
        for (float s : {-1.f, 1.f}) {
            for (int j = 0; j < 5; ++j)
                v.local(at(0, s * .6f, .1f + j * .15f) * Mat4::rotation_x(-s * .65f))
                    .box({}, {lw, .17f, .012f}, trim);
            v.local(at(0, s * .44f, .97f) * Mat4::rotation_x(-s * .2f))
                .box({}, {lw + .35f, 1.02f, .03f}, roofing, .008f);
            v.box({s * lw * .5f, 0, .42f}, {.05f, 1.32f, .96f}, trim);
        }
        for (float u : {-lw * .25f, 0.f, lw * .25f}) v.box({u, 0, .42f}, {.05f, 1.3f, .92f}, steel);
        // Dust extraction fan cowl on the downhill slope.
        auto fan = a.as(top).local(at(-1.5f, 1.55f, ridgeZ - 1.55f * roofPitch));
        fan.box({0, 0, .1f}, {.8f, .8f, .34f}, trim, .02f);
        fan.drum(.3f, .3f, .2f, 1.25f, dull, 28);
        fan.drum(.46f, .08f, 1.4f, 1.66f, dull, 28);
        for (int k = 0; k < 3; ++k)
            fan.tube(radial(k * kTwoPi / 3) * .29f + Z * 1.2f, radial(k * kTwoPi / 3) * .34f + Z * 1.45f, .012f,
                     steel, 6);

        // Tower legs and X bracing below the machine floor.
        a.part = trestle;
        float lx = hx - .25f, ly = hy - .25f;
        for (float sx : {-1.f, 1.f})
            for (float sy : {-1.f, 1.f}) {
                Vec3 b{sx * lx, sy * ly, 0};
                a.wide(b + Z * .42f, b + Z * (floor - .1f), .3f, .3f, steel);
                a.as(footing).box(b - Z * .12f, {1.7f, 1.7f, .5f}, cement, .05f);
                a.as(footing).box(b + Z * .14f, {1.f, 1.f, .44f}, cast, .05f, sy * .2f);
                a.box(b + Z * .4f, {.56f, .56f, .05f}, steel, .004f);
                for (float k : {-.21f, .21f})
                    for (float m : {-.21f, .21f}) bolt(a, b + Vec3{k, m, .425f}, Z, .034f);
            }
        int tiers = std::max(2, int(std::lround(floor / 3.4f)));
        for (int j = 0; j < tiers; ++j) {
            float lo = lerpf(.7f, floor - .3f, float(j) / tiers),
                  hi = lerpf(.7f, floor - .3f, float(j + 1) / tiers);
            for (float s : {-1.f, 1.f}) {
                a.wide({-lx, s * ly, hi}, {lx, s * ly, hi}, .26f, .18f, steel);
                a.wide({s * lx, -ly, hi}, {s * lx, ly, hi}, .26f, .18f, steel);
                a.beam({s * lx, -ly, lo}, {s * lx, ly, hi}, .09f, .09f, steel);
                a.beam({s * lx, ly, lo}, {s * lx, -ly, hi}, .09f, .09f, steel);
                // The lowest long bays stay clear for the haul truck.
                if (j) {
                    a.beam({-lx, s * ly, lo}, {lx, s * ly, hi}, .09f, .09f, steel);
                    a.beam({lx, s * ly, lo}, {-lx, s * ly, hi}, .09f, .09f, steel);
                } else
                    for (float e : {-1.f, 1.f})
                        a.beam({e * lx, s * ly, hi - 1.3f}, {e * (lx - 1.3f), s * ly, hi - .1f}, .09f, .09f,
                               steel);
            }
        }
        // Hopper throat, rock-box flanges and a telescopic loading spout.
        a.part = chute;
        auto c = a.local(at(.35f, 0, 0) * turn(kPi / 4));
        const float q = std::sqrt(2.f);
        c.add(geom_ops::make_cylinder(.5f * q, 1.25f * q, 1.9f, 4, 1, patch, chute, false),
              at(0, 0, floor - 2.0f));
        c.drum(.5f * q, .5f * q, floor - 3.1f, floor - 2.f, steel, 4);
        for (float z : {floor - .15f, floor - 2.f, floor - 3.1f})
            c.drum((z > floor - 1 ? 1.32f : .6f) * q, (z > floor - 1 ? 1.32f : .6f) * q, z - .05f, z + .05f,
                   trim, 4);
        auto t = a.local(at(.35f, 0, 0));
        float low = std::max(3.6f, floor - 6.1f);
        for (int k = 0; k < 9; ++k) {
            float zt = lerpf(floor - 3.1f, low, k / 9.f), zb = lerpf(floor - 3.1f, low, (k + 1) / 9.f);
            t.drum(.46f, .4f, zb, zt, canvas(), 28);
            t.pipe(.42f, .49f, zb - .03f, zb + .03f, steel, 28);
        }
        t.drum(.62f, .44f, low - .5f, low, carcass, 28);
        for (float s : {-1.f, 1.f}) t.tube({0, s * .56f, low - .1f}, {0, s * .56f, floor - 3.f}, .01f, dull, 6);
        // Drive on an outrigger platform beside the head pulley.
        a.part = belt;
        a.box({hx + .75f, -1.1f, floor + .02f}, {1.7f, 2.2f, .12f}, dull);
        for (float y : {-2.f, -.2f})
            a.beam({hx - .1f, y, floor - 1.2f}, {hx + 1.5f, y, floor - .05f}, .1f, .1f, steel);
        a.box({hx + .8f, -1.5f, floor + .5f}, {.7f, .8f, .8f}, steel, .05f);
        a.tube({hx + .8f, -1.05f, floor + .6f}, {hx + .8f, -.75f, floor + .6f}, .2f, yellow, 20);
        a.tube({hx + .8f, -.75f, floor + .6f}, {hx + .8f, .0f, floor + .6f}, .3f, motor, 28);
        rail(a.as(walkway),
             {{hx + .02f, -2.2f, floor + .1f},
              {hx + 1.6f, -2.2f, floor + .1f},
              {hx + 1.6f, 0, floor + .1f},
              {hx + .02f, 0, floor + .1f}},
             yellow, 1.1f);

        // Landing outside the +Y door joins the catwalk and an escape ladder.
        a.part = walkway;
        grating(a, {-.4f, hy + .62f, floor - .02f}, {w, 1.2f}, dull);
        grating(a, {-hx - .2f, wide * .5f + 1.5f, floor - .021f}, {.5f, 1.5f}, dull);
        rail(a, {{hx - .4f, hy + .05f, floor}, {hx - .4f, hy + 1.22f, floor}, {-hx + .95f, hy + 1.22f, floor}},
             yellow);
        for (float u : {-hx + .1f, 0.f, hx - .5f})
            a.beam({u, hy - .2f, floor - 1.1f}, {u, hy + 1.2f, floor - .12f}, .08f, .09f, steel);
        ladder(a.local(at(hx - .42f, hy + 1.2f, 0) * turn(kHalfPi)), .1f, floor, dull);
        rail(a,
             {{-hx + .95f, hy + 1.22f, floor},
              {-hx - .4f, hy + 1.22f, floor},
              {-hx - .4f, wide * .5f + .95f, floor}},
             yellow);
    }
    MaterialId canvasId = 0;
    MaterialId canvas() {
        if (!canvasId) canvasId = finish("dust_sock_canvas", {.16f, .15f, .13f}, .22f, .9f, 0, B::LimeMortar);
        return canvasId;
    }

    void loading() {
        // Feed hopper and enclosed tail end behind concrete push walls.
        float w = 4.4f, d = 4.2f, h = 5.9f, cx = x0 - w * .5f + .75f;
        auto a = group("Tail house", tail, at(cx, 0, 0));
        Profile p;
        p.pitch = .152f;
        p.depth = .027f;
        p.cover = .91f;
        p.lap = 3.1f;
        a.as(footing).box({0, 0, .75f}, {w + .3f, d + .3f, 3.1f}, cast, .06f);
        for (int k = 0; k < 4; ++k) {
            bool gable = k % 2;
            auto f = a.local(turn(k * kHalfPi) * at(0, -(gable ? w : d) * .5f, 0));
            std::vector<Opening> holes;
            if (k == 2) holes.push_back({-.45f, .45f, 2.3f, 4.42f});
            if (k == 3) holes.push_back({-1.3f, 1.3f, 2.6f, 4.9f});
            sheet(f, gable ? d : w, 2.3f, h, skin, p, holes, gable ? .2f : 0, 1.5f);
            f.box({0, -.045f, 2.34f}, {(gable ? d : w) + .08f, .06f, .16f}, trim, .006f);
            for (float s : {-1.f, 1.f})
                f.box({s * ((gable ? d : w) * .5f - .02f), -.03f, (2.3f + h) * .5f}, {.18f, .09f, h - 2.3f},
                      trim, .008f);
            if (k == 2) personnel(f, 0, 2.3f, motor, trim);
            if (k == 3) {
                surround(f, holes[0], trim, .12f);
                for (int j = 0; j < 9; ++j)
                    f.box({-1.17f + j * .29f, .03f + .012f * (j % 2), 3.75f}, {.31f, .008f, 2.3f}, carcass);
            }
        }
        a.box({0, 0, 4}, {w - .5f, d - .5f, 3.4f}, dark);
        float eave = d * .5f + .25f, side = std::hypot(eave, eave * .2f);
        for (int s : {-1, 1}) {
            auto r = a.as(top).local(turn(s > 0 ? kPi : 0) * at(0, -eave, h - .02f) *
                                     Mat4::rotation_x(-kHalfPi + std::atan(.2f)));
            sheet(r, w + .5f, 0, side, roofing, p, {}, 0, 1.5f);
            r.box({0, .06f, side * .5f}, {w + .4f, .08f, side - .04f}, frame);
            if (snowDepth > .03f)
                r.as(snowPart).box({0, -.03f - .06f * snowDepth, side * .5f}, {w + .4f, .14f * snowDepth, side},
                                   snow, .02f);
        }
        a.as(top).box({0, 0, h + eave * .2f + .0f}, {w + .5f, .4f, .04f}, trim, .01f);
        a.part = walkway;
        grating(a, {0, d * .5f + .8f, 2.26f}, {1.7f, 1.3f}, dull);
        flight(a, {-4.05f, d * .5f + .8f, .08f}, {-.85f, d * .5f + .8f, 2.26f}, .95f, steel, yellow);
        rail(a, {{-.85f, d * .5f + 1.44f, 2.3f}, {.85f, d * .5f + 1.44f, 2.3f}}, yellow);
        // Grizzly-topped receiving hopper on the west face.
        auto g = a.as(footing).local(at(-w * .5f - 2.1f, 0, 0));
        for (float s : {-1.f, 1.f}) g.box({0, s * 1.95f, .85f}, {3.7f, .35f, 3.3f}, cast, .04f, s * .2f);
        g.box({1.6f, 0, .85f}, {.35f, 3.7f, 3.3f}, cast, .04f);
        g.as(spill).box({0, 0, .6f}, {3.2f, 3.6f, 1.2f}, ash, .3f);
        for (int i = 0; i < 9; ++i)
            g.as(tail).box({-1.5f + i * .36f, 0, 1.55f}, {.05f, 3.6f, .16f}, wear > .3f ? rust : steel);
        // Switch pillar and conduit at the foot of the stair.
        auto e = a.as(tail).local(at(1.6f, d * .5f + .22f, 0));
        e.box({0, .1f, 1.35f}, {.7f, .34f, 1.1f}, steel, .02f);
        e.box({0, .28f, 1.35f}, {.62f, .02f, 1.02f}, trim, .008f);
        for (float x : {-.2f, 0.f, .2f}) e.tube({x, .1f, -.1f}, {x, .1f, .85f}, .028f, dull, 10);
    }

    // Smooth-sided cones of fines under the spout and along the belt line.
    void heap(const char* tag, Vec3 c, Vec2 r, float h) {
        auto a = group("Spilled fines", spill);
        Mesh& m = *a.mesh;
        m.default_material = ash;
        m.default_part = spill;
        Vec3 shift = Rng(seed.child(tag)).unit_sphere() * 23;
        constexpr int n = 72, rings = 22;
        for (int j = 0; j <= rings; ++j)
            for (int i = 0; i <= n; ++i) {
                float t = float(j) / rings;
                Vec3 e = radial(i == n ? 0 : i * kTwoPi / n);
                float edge = 1 + .34f * fbm(e * 1.7f + shift, 3) + .1f * gradient_noise(e * 7.f + shift);
                Vec3 p = c + Vec3{e.x * r.x, e.y * r.y, 0} * (t * edge);
                float body = std::pow(std::max(0.f, 1 - t), 1.25f);
                p.z = c.z + h * body * (1 + .22f * gradient_noise(p * 1.9f + shift)) +
                      .025f * (1 - t) * gradient_noise(p * 9) - .035f * std::pow(t, 5.f);
                SurfaceAttrs s;
                s.color_jitter = clampf(1.1f * fbm(p * 1.3f + shift, 3) + .3f * t, -1, 1);
                s.moisture = .4f * env.moisture;
                m.positions.push_back(p);
                m.uvs.push_back({p.x, p.y});
                m.attrs.push_back(s);
                if (i == n || j == rings) continue;
                uint32_t b = m.positions.size() - 1, d = b + n + 1;
                m.indices.insert(m.indices.end(), {b, d, d + 1, b, d + 1, b + 1});
            }
        geom_ops::compute_tangents(m);
    }

    void yard() {
        auto a = group("Yard slab", pad);
        float west = x0 - 9.4f, east = headX + 7.4f, half = 5.4f;
        slabs(a, {west, -half}, {east, half}, .06f, 3.6f, paving);
        for (float s : {-1.f, 1.f})
            for (float x : {headX - 1.6f, headX + 6.1f}) {
                auto b = a.as(footing).local(at(x, s * 3.2f, 0));
                b.drum(.14f, .14f, -.3f, 1.1f, yellow, 20);
                b.drum(.14f, .05f, 1.1f, 1.17f, yellow, 20);
                for (float z : {.45f, .8f}) b.drum(.144f, .144f, z, z + .13f, rubber, 20);
            }
        heap("spout", {headX + 2.5f, .2f, .06f}, {1.9f, 1.6f}, .5f);
        heap("tail", {x0 - 7.4f, .3f, .06f}, {1.6f, 2.3f}, .75f);
        for (int i = 0; i < 11; ++i) {
            Rng r(seed.child("drip", i));
            float t = r.uniform(), y = r.range(-1.1f, 1.f), s = r.range(.8f, 2.3f), k = r.range(.4f, .8f);
            heap(("drip" + std::to_string(i)).c_str(), {lerpf(x0 + 1, headX - 1, t), y, .058f},
                 {s * 1.3f, s * k}, .05f + .05f * k);
        }
        prepareScatter();
        shoulder({west, -half}, {east, half}, 2.2f);
        CutoutVolume cut;
        cut.center = {(west + east) * .5f, 0, 0};
        cut.half_extents = {(east - west) * .5f + 3.4f, half + 3.4f, 3};
        cut.blend_width = 5;
        asset.cutouts.push_back(cut);
        auto& t = asset.terrain_hint;
        t.patch_radius = std::max(52.f, len + 26);
        t.slope_deg = 1;
        t.relief_amplitude = .45f;
        t.ground_material = t.accent_material = mat_id(B::MossLichen);
        t.accent_radius = 18;
        t.grass_density = .3f;
        t.preferred_camera_dist = 2.2f * len;
        t.preferred_target_z = headZ * .62f;
    }

    void build() {
        gallery();
        catwalk();
        bent(.3f * len, 0);
        bent(.72f * len, 1);
        house();
        loading();
        yard();
        asset.estimated_mass_kg = 1150.0 * len + 41000 + 2350.0 * (.45 * (run + 17) * 10.8 + 46);
        wrap();
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "coal_ash_conveyor_gallery";
    out.category = "structure.industrial";
    Conveyor(out, seed, env, params).build();
    return true;
}
}  // namespace

SIERRA_DEFINE_ASSET(
    "coal_ash_conveyor_gallery", "structure.industrial",
    "Inclined corrugated-steel belt gallery on braced trestles with head transfer house and tail hopper",
    generate_asset)
