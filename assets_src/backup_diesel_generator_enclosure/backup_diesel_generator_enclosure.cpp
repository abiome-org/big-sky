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
constexpr auto gravelMat = mat_id(B::GravelRoad);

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

struct Genset : Site {
    using Site::Site;
    float L = clampf(params.get_float("length", 8), 4.5f, 14),
          W = clampf(params.get_float("width", 2.6f), 1.8f, 3.6f);
    float height = clampf(params.get_float("height", 3.2f), 2.4f, 4.2f);
    static constexpr float slabTop = .16f;
    float tankTop = slabTop + .19f * height, roofZ = slabTop + height;
    float hx = L * .5f, hy = W * .5f;

    PartId pad = asset.register_part("Equipment pad", "ground.pavement");
    PartId tank = asset.register_part("Sub-base fuel tank", "energy.fuel_tank");
    PartId shell = asset.register_part("Sound-attenuated panels", "building.wall");
    PartId lid = asset.register_part("Enclosure roof", "building.roof");
    PartId doors = asset.register_part("Access doors and latches", "building.door");
    PartId grille = asset.register_part("Radiator and intake louvres", "building.ventilation");
    PartId exhaust = asset.register_part("Silencer and exhaust stack", "energy.exhaust");
    PartId power = asset.register_part("Switchgear and conduit", "infrastructure.electrical");
    PartId safety = asset.register_part("Bollards and placards", "infrastructure.barrier");

    MaterialId enamel(const char* name, Vec3 rgb, float nir) {
        auto m = asset.custom_materials.get(finish(name, rgb, nir, .4f + .14f * wear));
        m.coat_weight = .12f * (1 - .7f * wear);
        m.coat_roughness = .24f;
        m.bump_strength = .025f;
        m.bump_scale = 30;
        return asset.custom_materials.set_material(m);
    }
    MaterialId paint = enamel("sand_beige_polyester",
                              clamp(Vec3{params.get_float("paint_r", .385f), params.get_float("paint_g", .355f),
                                         params.get_float("paint_b", .27f)},
                                    0, 1),
                              .47f);
    MaterialId black = enamel("satin_black_chassis", {.021f, .022f, .023f}, .04f);
    MaterialId grey = enamel("switchgear_grey", {.29f, .31f, .31f}, .33f);
    MaterialId hot = finish("aluminised_muffler", {.27f, .255f, .235f}, .28f, .47f, .66f);
    MaterialId scorched = finish("heat_blued_stack", {.12f, .095f, .078f}, .16f, .56f, .45f);
    MaterialId soot = finish("diesel_soot", {.017f, .015f, .013f}, .02f, .92f, 0, B::RustedSteel);
    MaterialId red = enamel("emergency_red", {.42f, .02f, .014f}, .47f);
    MaterialId white = enamel("placard_white", {.6f, .6f, .57f}, .62f);
    MaterialId core = finish("radiator_core", {.028f, .029f, .029f}, .04f, .6f, .2f);
    MaterialId stainless = finish("brushed_stainless", {.42f, .42f, .41f}, .44f, .3f, .92f);
    MaterialId glass() {
        auto m = asset.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = "control_window";
        m.reflectance = Spectrum12::from_rgb_and_nir({.05f, .055f, .055f}, .05f);
        return asset.custom_materials.register_material(m);
    }
    MaterialId pane = glass();

    // Folded sheet panel. A dense face carries rain wash and road splash, so
    // the finish varies over the panel instead of once per polygon.
    void panel(const Rig& a, Vec3 c, Vec2 size, float thick, MaterialId mat, float tone = 0) const {
        a.box(c + Y * (thick * .5f), {size.x, thick, size.y}, mat, std::min(.012f, thick * .4f), tone);
        Mesh m;
        m.default_material = mat;
        m.default_part = a.part;
        int nx = std::max(3, int(size.x / .045f)), nz = std::max(3, int(size.y / .06f));
        Vec3 o = a.frame.transform_point(c);
        for (int j = 0; j <= nz; ++j)
            for (int i = 0; i <= nx; ++i) {
                float u = float(i) / nx - .5f, v = float(j) / nz - .5f;
                Vec3 p{u * (size.x - .03f), 0, v * (size.y - .03f)};
                Vec3 q = o + p;
                float wash =
                    gradient_noise(q * Vec3{7.5f, 7.5f, .8f}) + .5f * gradient_noise(q * Vec3{23, 23, 1.9f});
                float cloud = gradient_noise(q * 1.7f);
                float low = std::exp(-(o.z + p.z - slabTop) / .42f),
                      top = std::exp(-(size.y * (.5f - v)) / .22f);
                SurfaceAttrs s;
                s.wear = saturate(wear * (.1f + .5f * std::max(0.f, wash) + .5f * low + .24f * top));
                s.color_jitter =
                    clampf(tone + .22f * cloud - wear * (.3f * std::max(0.f, wash) + .5f * low), -1, 1);
                s.moisture = .5f * env.moisture * low;
                // Thin sheet oil-cans very slightly between its stiffeners.
                p.y = -.0012f +
                      .0016f * std::sin(kPi * (u + .5f)) * std::sin(kPi * (v + .5f)) * gradient_noise(o * 3.1f);
                m.positions.push_back(c + p);
                m.uvs.push_back({p.x, p.z});
                m.attrs.push_back(s);
                if (i == nx || j == nz) continue;
                uint32_t b = m.positions.size() - 1, d = b + nx + 1;
                m.indices.insert(m.indices.end(), {b, b + 1, d + 1, b, d + 1, d});
            }
        a.add(m);
    }

    // Rust weeps from a fixing, tapering as it runs down the enamel.
    void weep(const Rig& a, Vec3 p, float length, float w) const {
        if (wear < .15f) return;
        Mesh m;
        m.default_part = a.part;
        m.default_material = rust;
        for (int k = 0; k <= 8; ++k) {
            float t = k / 8.f, wide = w * (1 - .85f * t) *
                                      (.75f + .5f * hash_float(uint32_t(k * 13 + int(p.x * 997) + 4000)));
            m.positions.push_back(p + Vec3{-wide * .5f, 0, -length * t});
            m.positions.push_back(p + Vec3{wide * .5f, 0, -length * t});
            if (!k) continue;
            uint32_t b = 2 * k;
            m.indices.insert(m.indices.end(), {b - 2, b, b + 1, b - 2, b + 1, b - 1});
        }
        a.add(m);
    }

    void latch(const Rig& a, float u, float z, float side) {
        a.box({u, -.004f, z}, {.115f, .016f, .2f}, stainless, .012f);
        a.box({u, -.0125f, z}, {.085f, .005f, .165f}, black, .002f);
        a.box({u, -.026f, z + .018f}, {.058f, .024f, .115f}, stainless, .01f);
        a.tube({u, -.012f, z - .062f}, {u, -.02f, z - .062f}, .011f, stainless, 12);
        a.box({u - side * .012f, -.03f, z + .07f}, {.05f, .02f, .02f}, stainless, .005f);
        weep(a, {u + .03f, -.0045f, z - .1f}, .16f * wear + .04f, .012f);
    }

    void vane(const Rig& a, Opening h) {
        float w = h.u1 - h.u0, cu = (h.u0 + h.u1) * .5f, cz = (h.z0 + h.z1) * .5f, t = .035f;
        a.box({cu, -.002f, cz}, {w - .02f, .006f, h.z1 - h.z0 - .02f}, soot);
        for (float s : {-1.f, 1.f}) {
            a.box({cu + s * w * .5f, -.014f, cz}, {t, .036f, h.z1 - h.z0 + t}, paint, .005f);
            a.box({cu, -.014f, cz + s * (h.z1 - h.z0) * .5f}, {w + t, .036f, t}, paint, .005f);
        }
        int n = std::max(3, int((h.z1 - h.z0) / .072f));
        for (int i = 0; i < n; ++i) {
            float z = lerpf(h.z0 + .02f, h.z1 - .02f, (i + .5f) / n);
            a.local(at(cu, -.02f, z) * Mat4::rotation_x(.82f))
                .box({}, {w - .02f, .078f, .005f}, paint, 0, .12f * ((i * 7) % 5 - 2));
        }
    }

    void door(const Rig& a, float u0, float u1, float hinge, bool vent, bool control) {
        float z0 = tankTop + .11f, z1 = roofZ - .16f, w = u1 - u0, cu = (u0 + u1) * .5f, cz = (z0 + z1) * .5f;
        float tone = (hash_float(uint32_t((u0 + 20) * 977 + hinge)) - .5f) * .3f;
        a.box({cu, .035f, cz}, {w + .024f, .02f, z1 - z0 + .024f}, rubber);
        panel(a, {cu, 0, cz}, {w - .012f, z1 - z0 - .012f}, .045f, paint, tone);
        // Edge pan folds give each leaf a crisp raised margin.
        for (float s : {-1.f, 1.f}) {
            a.box({cu + s * (w * .5f - .03f), -.006f, cz}, {.034f, .014f, z1 - z0 - .03f}, paint, .004f, tone);
            a.box({cu, -.006f, cz + s * ((z1 - z0) * .5f - .03f)}, {w - .05f, .014f, .034f}, paint, .004f,
                  tone);
        }
        float side = hinge, edge = cu + side * (w * .5f + .003f);
        for (float t : {.13f, .5f, .87f}) {
            float z = lerpf(z0, z1, t);
            a.box({edge - side * .05f, -.012f, z}, {.085f, .008f, .12f}, stainless, .002f);
            a.box({edge + side * .04f, -.012f, z}, {.06f, .008f, .12f}, stainless, .002f);
            a.tube({edge, -.021f, z - .065f}, {edge, -.021f, z + .065f}, .011f, stainless, 12);
            for (float k : {-.035f, .035f}) bolt(a, {edge - side * .06f, -.016f, z + k}, -Y, .0085f);
            weep(a, {edge - side * .06f, -.0045f, z - .06f},
                 wear * (.12f + .3f * hash_float(uint32_t(z * 991))), .016f);
        }
        float free = cu - side * (w * .5f - .12f);
        latch(a, free, z0 + .43f * (z1 - z0), side);
        if (vent)
            vane(a.as(grille), {cu - w * .5f + .13f, cu + w * .5f - .13f, z0 + .14f, z0 + .33f * (z1 - z0)});
        if (!control) return;
        a.box({cu, -.008f, z1 - .5f}, {.5f, .022f, .42f}, black, .012f);
        a.box({cu, -.019f, z1 - .5f}, {.42f, .006f, .34f}, pane);
        a.box({cu + .08f, -.012f, z1 - .5f}, {.2f, .004f, .14f}, core);
        a.box({cu - .02f, -.004f, z1 - .86f}, {.2f, .01f, .11f}, yellow, .003f);
        a.tube({cu - .02f, -.008f, z1 - .86f}, {cu - .02f, -.035f, z1 - .86f}, .022f, red, 20);
        a.tube({cu - .02f, -.035f, z1 - .86f}, {cu - .02f, -.056f, z1 - .86f}, .034f, red, 20);
    }

    void placard(const Rig& a, float u, float z, float w, float h, MaterialId field, bool band) const {
        a.box({u, -.0035f, z}, {w, .005f, h}, white, .001f);
        a.box({u, -.0066f, band ? z + h * .33f : z}, {w * .92f, .002f, band ? h * .26f : h * .88f}, field);
        for (int k = 0; band && k < 4; ++k)
            a.box({u - w * .04f * (k % 2), -.0066f, z + h * (.1f - .13f * k)},
                  {w * (.8f - .1f * (k % 2)), .002f, h * .045f}, black);
    }

    void enclosure() {
        auto a = group("Enclosure frame", shell);
        float mid = (tankTop + roofZ) * .5f, tall = roofZ - tankTop;
        a.box({0, 0, mid}, {L - .16f, W - .16f, tall - .04f}, rubber);
        a.box({0, 0, tankTop + .05f}, {L, W, .1f}, black, .008f);
        for (float x : {-1.f, 1.f})
            for (float y : {-1.f, 1.f})
                a.box({x * (hx - .035f), y * (hy - .035f), mid}, {.075f, .075f, tall - .02f}, paint, .014f);
        for (int s : {1, -1}) {
            auto w = group("Service side", shell, turn(s > 0 ? kPi : 0) * at(0, -hy, 0));
            w.box({0, .02f, roofZ - .085f}, {L - .1f, .05f, .13f}, paint, .008f);
            // The +Y elevation is mirrored, so its first bay is nearest +X.
            float left = -hx + .08f, right = hx - .08f, bay = (right - left - .5f - .95f - .82f) / 6;
            float z0 = tankTop + .11f, z1 = roofZ - .16f, cz = (z0 + z1) * .5f, u = left;
            auto post = [&](float x) {
                w.box({x, .012f, mid}, {.055f, .05f, tall - .06f}, paint, .006f, -.05f);
            };
            panel(w, {u + .25f, 0, cz}, {.47f, z1 - z0}, .04f, paint, .1f);
            for (int k = 0; k < 9; ++k)
                for (float e : {.035f, .465f})
                    bolt(w, {u + e, -.002f, lerpf(z0 + .05f, z1 - .05f, k / 8.f)}, -Y, .009f);
            u += .5f;
            post(u);
            door(w.as(doors), u + .035f, u + .92f, 1, false, s > 0);
            u += .95f;
            for (int i = 0; i < 6; ++i) {
                if (i % 2 == 0) post(u);
                float a0 = u + (i % 2 ? .008f : .035f), a1 = u + bay - (i % 2 ? .035f : .008f);
                door(w.as(doors), a0, a1, i % 2 ? 1 : -1, i == 0 || i == 3 || i == 4, false);
                u += bay;
            }
            post(u);
            panel(w, {(u + right) * .5f + .02f, 0, cz}, {right - u - .05f, z1 - z0}, .04f, paint, -.12f);
            for (int k = 0; k < 9; ++k)
                for (float e : {u + .06f, right - .035f})
                    bolt(w, {e, -.002f, lerpf(z0 + .05f, z1 - .05f, k / 8.f)}, -Y, .009f);
            placard(w.as(safety), u + .42f, z1 - .42f, .32f, .24f, red, true);
            placard(w.as(safety), u + .42f, z1 - .75f, .26f, .19f, yellow, true);
            if (s > 0) placard(w.as(safety), left + .25f, z1 - .55f, .24f, .32f, black, true);
        }
        ends(mid);
    }

    void ends(float mid) {
        // Radiator discharge: deep framed blades over a bird screen and core.
        auto a = group("Radiator discharge", grille, turn(-kHalfPi) * at(0, -hx, 0));
        float z0 = tankTop + .24f, z1 = roofZ - .27f, half = hy - .2f;
        a.as(shell).box({0, .02f, mid}, {W - .12f, .04f, roofZ - tankTop - .1f}, paint, .006f);
        a.box({0, -.004f, (z0 + z1) * .5f}, {2 * half, .01f, z1 - z0}, core);
        for (int i = 0; i < int(2 * half / .05f); ++i)
            a.box({-half + .025f + i * .05f, -.018f, (z0 + z1) * .5f}, {.004f, .004f, z1 - z0}, dull);
        for (int i = 0; i < int((z1 - z0) / .05f); ++i)
            a.box({0, -.021f, z0 + .025f + i * .05f}, {2 * half, .004f, .004f}, dull);
        int blades = int((z1 - z0) / .118f);
        for (int i = 0; i < blades; ++i) {
            float z = lerpf(z0, z1, (i + .5f) / blades);
            float sag = env.wind_damage > .3f && i % 5 == 2 ? .3f * env.wind_damage : 0;
            a.local(at(0, -.115f, z) * Mat4::rotation_x(.74f + sag))
                .box({}, {2 * half, .155f, .007f}, paint, 0, .1f * ((i * 3) % 4 - 1.5f));
            a.box({0, -.168f, z - .052f}, {2 * half, .012f, .022f}, paint, .003f);
        }
        for (float s : {-1.f, 0.f, 1.f})
            a.box({s * half, -.1f, (z0 + z1) * .5f}, {s == 0 ? .025f : .06f, .2f, z1 - z0 + .06f}, paint,
                  .006f);
        a.box({0, -.1f, z0 - .01f}, {2 * half + .06f, .22f, .05f}, paint, .006f);
        a.box({0, -.12f, z1 + .02f}, {2 * half + .1f, .27f, .05f}, paint, .006f);
        for (int i = 0; i < 9; ++i)
            for (float s : {-1.f, 1.f})
                bolt(a, {s * half, -.2f, lerpf(z0 + .05f, z1 - .05f, i / 8.f)}, -Y, .009f);
        placard(a.as(safety), 0, roofZ - .17f, .42f, .1f, yellow, false);

        // Combustion and cooling air enters through two acoustic hoods.
        auto b = group("Air intake hoods", grille, turn(kHalfPi) * at(0, -hx, 0));
        panel(b.as(shell), {0, 0, mid}, {W - .14f, roofZ - tankTop - .14f}, .04f, paint);
        b = b.local(at(.33f, 0, 0));  // Keeps clear of the tank vents.
        for (int k = 0; k < 2; ++k) {
            float top = roofZ - .2f - k * .74f, h = .68f, reach = .34f, w = 1.56f;
            b.box({0, -.006f, top - h * .55f}, {w - .1f, .01f, h * .85f}, soot);
            Mesh hood;
            hood.default_part = grille;
            hood.default_material = paint;
            hood.double_sided = true;
            auto quad = [&](Vec3 p, Vec3 q, Vec3 r, Vec3 s) {
                uint32_t n = hood.positions.size();
                hood.positions.insert(hood.positions.end(), {p, q, r, s});
                hood.indices.insert(hood.indices.end(), {n, n + 1, n + 2, n, n + 2, n + 3});
            };
            float o = w * .5f, lip = top - h * .72f;
            quad({-o, 0, top}, {-o, -reach, top - .17f}, {o, -reach, top - .17f}, {o, 0, top});
            quad({-o, -reach, top - .17f}, {-o, -reach, lip}, {o, -reach, lip}, {o, -reach, top - .17f});
            for (float s : {-1.f, 1.f}) {
                quad({s * o, 0, top}, {s * o, -reach, top - .17f}, {s * o, -reach, lip}, {s * o, 0, top - h});
                b.beam({s * o, -.004f, top}, {s * o, -.004f, top - h}, .05f, .01f, paint);
            }
            b.add(hood);
            b.tube({-o, -reach, lip}, {o, -reach, lip}, .012f, paint, 10);
            b.tube({-o, -reach, top - .17f}, {o, -reach, top - .17f}, .01f, paint, 10);
            for (int i = 0; i < 9; ++i)
                b.box({(i - 4) * w / 9, -.03f, top - h * .55f}, {.05f, .04f, h * .8f}, core);
            for (int i = 0; i < 7; ++i)
                for (float s : {-1.f, 1.f})
                    bolt(b, {s * (o + .02f), -.004f, top - .06f - i * .095f}, -Y, .008f);
        }
    }

    void roof() {
        auto a = group("Roof panels", lid);
        float over = .045f, rise = .05f;
        int n = std::max(3, int(std::lround(L / 1.33f)));
        float w = (L + 2 * over) / n;
        for (int s : {-1, 1}) {
            // Each half falls to its own drip edge.
            auto r = a.local(turn(s > 0 ? kPi : 0) * at(0, -hy - over, roofZ - .02f) *
                             Mat4::rotation_x(std::atan(rise / hy) - kHalfPi));
            float run = std::hypot(hy + over, rise);
            for (int i = 0; i < n; ++i)
                panel(r, {-hx - over + (i + .5f) * w, -.03f, run * .5f}, {w - .006f, run}, .028f, paint,
                      (hash_float(uint32_t(i * 7 + s + 9)) - .5f) * .25f);
            a.box({0, s * (hy + over), roofZ - .055f}, {L + 2 * over, .016f, .09f}, paint, .004f);
        }
        for (float s : {-1.f, 1.f})
            a.box({s * (hx + over), 0, roofZ - .04f}, {.016f, W + 2 * over, .12f}, paint, .004f);
        a.box({0, 0, roofZ + rise + .012f}, {L + 2 * over, .12f, .022f}, paint, .006f);
        for (int i = 0; i <= n; ++i) {
            float x = clampf(-hx - over + i * w, -hx - over + .03f, hx + over - .03f);
            for (float s : {-1.f, 1.f}) {
                a.beam({x, 0, roofZ + rise + .012f}, {x, s * (hy + over), roofZ + .014f}, .05f, .035f, paint,
                       .008f);
                for (float t : {.15f, .4f, .65f, .9f})
                    if (i && i < n) bolt(a, {x + .036f, s * hy * t, roofZ + rise * (1 - t) + .012f}, Z, .009f);
            }
        }
        for (float x : {-1.f, 1.f})
            for (float y : {-1.f, 1.f}) {
                auto e = a.local(at(x * (hx - .42f), y * (hy - .1f), roofZ + .01f));
                e.box({0, 0, .015f}, {.2f, .13f, .02f}, dull, .004f);
                for (int k = 0; k < 14; ++k) {
                    float p = kPi * 1.3f * (k / 14.f) - .47f, q = kPi * 1.3f * ((k + 1) / 14.f) - .47f;
                    e.tube({.055f * std::cos(p), 0, .075f + .055f * std::sin(p)},
                           {.055f * std::cos(q), 0, .075f + .055f * std::sin(q)}, .013f, dull, 10);
                }
                for (float k : {-.07f, .07f}) bolt(e, {k, 0, .025f}, Z, .012f);
            }
        drift(a, {0, 0, roofZ + .02f}, {L, W}, .15f);
        // Radiator fill hatch and a pair of dome vents.
        a.box({-hx + 1.1f, .35f, roofZ + .06f}, {.46f, .46f, .07f}, paint, .015f);
        a.box({-hx + 1.1f, .1f, roofZ + .1f}, {.14f, .03f, .02f}, stainless, .004f);
        for (float y : {-.62f, .62f}) {
            auto v = a.as(grille).local(at(hx - .95f, y, roofZ + .02f));
            v.drum(.14f, .14f, 0, .16f, paint, 28);
            v.drum(.22f, .2f, .15f, .19f, paint, 28);
            v.drum(.2f, .07f, .19f, .25f, paint, 28);
        }
    }

    void silencer() {
        auto a = group("Roof silencer", exhaust, at(.05f * L, -.08f * W, roofZ));
        float r = .37f, z = .74f, half = clampf(.17f * L, .8f, 1.6f);
        auto c = a.local(at(0, 0, z) * Mat4::rotation_y(kHalfPi));
        c.drum(r, r, -half, half, hot, 56);
        const std::array<Vec2, 5> dome = {Vec2{1, 0}, {.96f, .06f}, {.8f, .12f}, {.5f, .165f}, {.2f, .18f}};
        for (float s : {-1.f, 1.f}) {
            auto e = a.aim({s * half, 0, z}, {s * (half + 1), 0, z});
            for (size_t k = 1; k < dome.size(); ++k)
                e.drum(r * dome[k - 1].x, r * dome[k].x, dome[k - 1].y, dome[k].y, hot, 56);
            c.drum(r + .012f, r + .012f, s * half - .018f, s * half + .018f, hot, 56);
        }
        c.drum(r + .008f, r + .008f, -.012f, .012f, hot, 56);
        a.box({0, -.28f, z + .24f}, {2 * half - .1f, .03f, .03f}, hot, .006f);  // Lock seam of the outer wrap.
        for (float x : {-.62f * half, .62f * half}) {
            auto s = a.local(at(x, 0, 0));
            s.box({0, 0, .1f}, {.16f, .92f, .05f}, black, .006f);
            for (float y : {-1.f, 1.f}) {
                s.box({0, y * .3f, .3f}, {.13f, .03f, .42f}, black, .004f);
                s.box({0, y * .4f, .14f}, {.14f, .12f, .02f}, black, .003f);
                for (float k : {-.045f, .045f}) bolt(s, {k, y * .41f, .128f}, Z, .014f);
                s.tube({0, y * (r + .02f), z - .3f}, {0, y * (r + .02f), z + .02f}, .01f, dull, 8);
            }
            c.drum(r + .01f, r + .01f, x - .026f, x + .026f, dull, 56);
        }
        // Flexible bellows rises through a rain collar into the inlet flange.
        float in = half * .28f;
        auto b = a.local(at(in, 0, 0));
        b.lathe({{.34f, .03f}, {.34f, .06f}, {.2f, .15f}, {.17f, .15f}}, 40, dull);
        for (int k = 0; k < 9; ++k)
            b.lathe({{.12f, .13f + k * .028f}, {.142f, .144f + k * .028f}, {.12f, .158f + k * .028f}}, 32,
                    stainless);
        b.drum(.2f, .2f, .36f, .38f, scorched, 32);
        for (int k = 0; k < 8; ++k) bolt(b, radial(k * kTwoPi / 8 + .2f) * .17f + Z * .38f, Z, .013f);
        // Outlet: long-radius elbow, stack and mitred lip pointing off the roof.
        float x = -half - .16f, up = .82f + .2f * height;
        a.tube({x + .06f, 0, z}, {x + .03f, 0, z}, .19f, scorched, 36);
        std::vector<Vec3> path{{-half - .05f, 0, z},        {x - .1f, 0, z},
                               {x - .27f, 0, z + .07f},     {x - .35f, 0, z + .25f},
                               {x - .36f, 0, z + .5f},      {x - .36f, 0, z + up - .3f},
                               {x - .4f, 0, z + up - .06f}, {x - .56f, 0, z + up + .1f},
                               {x - .74f, 0, z + up + .14f}};
        a.sweep(path, .112f, scorched, 28, 8);
        auto lip = a.aim(path[7], path[8]);
        float reach = length(path[8] - path[7]);
        lip.pipe(.098f, .118f, reach - .02f, reach + .035f, scorched, 32);
        lip.drum(.1f, .1f, reach + .001f, reach + .004f, soot, 28);
        a.tube({x - .36f, 0, z + .56f}, {x - .36f, 0, z + .6f}, .165f, scorched, 32);
        for (float s : {-1.f, 1.f})
            a.tube({x - .36f, s * .11f, z + .62f}, {x - .2f, s * .75f, .05f}, .012f, dull, 8);
        // Drain cock keeps condensate out of the wrapper.
        a.tube({-half + .12f, 0, z - r}, {-half + .12f, 0, z - r - .12f}, .016f, stainless, 10);
        a.box({-half + .12f, .03f, z - r - .08f}, {.02f, .09f, .014f}, red, .003f);
    }

    void fuel() {
        auto a = group("Double-wall base tank", tank);
        float z0 = slabTop, h = tankTop - z0;
        a.box({0, 0, z0 + h * .5f + .03f}, {L - .04f, W - .06f, h - .06f}, black, .012f);
        for (float s : {-1.f, 1.f}) {
            auto f = a.local(turn(s > 0 ? kPi : 0) * at(0, -hy + .02f, z0));
            f.box({0, 0, .035f}, {L + .06f, .13f, .07f}, black, .006f);
            f.box({0, 0, h - .02f}, {L + .02f, .1f, .04f}, black, .006f);
            int ribs = std::max(4, int(L / 1.1f));
            for (int i = 0; i <= ribs; ++i)
                f.box({lerpf(-hx + .1f, hx - .1f, float(i) / ribs), -.012f, h * .5f}, {.05f, .07f, h - .06f},
                      black, .006f);
            for (float u : {-hx + .45f, 0.f, hx - .45f}) {
                f.box({u, -.1f, .02f}, {.24f, .16f, .025f}, black, .004f);
                bolt(f, {u, -.12f, .033f}, Z, .026f);
                weep(f, {u, -.034f, h * .6f}, .2f * wear, .02f);
            }
            for (float u : {-hx + .9f, hx - .9f}) {
                f.box({u, -.05f, h * .55f}, {.16f, .05f, .2f}, black, .012f);
                f.tube({u, -.075f, h * .55f}, {u, -.079f, h * .55f}, .045f, soot, 20);
            }
        }
        // Lockable fill port in its spill box, with overfill lamp and gauge.
        auto p = a.local(turn(kPi) * at(-hx + 1.2f, -hy, tankTop - .02f));
        p.box({0, -.2f, -.1f}, {.46f, .34f, .26f}, grey, .014f);
        p.box({0, -.2f, .035f}, {.49f, .37f, .02f}, dull, .006f);
        auto n = p.local(at(-.06f, -.21f, .04f));
        n.drum(.062f, .062f, 0, .12f, stainless, 28);
        n.drum(.085f, .085f, .12f, .15f, red, 28);
        n.drum(.085f, .06f, .15f, .19f, red, 28);
        n.box({0, 0, .21f}, {.15f, .022f, .04f}, red, .006f);
        n.box({.09f, 0, .15f}, {.035f, .025f, .055f}, yellow, .005f);
        p.local(at(.13f, -.2f, .04f)).drum(.04f, .04f, 0, .1f, dull, 20);
        p.aim({.13f, -.2f, .2f}, {.13f, -1.f, .25f}).drum(.055f, .055f, -.03f, .03f, white, 24);
        p.box({0, -.374f, -.08f}, {.3f, .004f, .09f}, yellow, .001f);
        for (int k = 0; k < 2; ++k)
            p.box({0, -.377f, -.066f - k * .03f}, {.24f - .05f * k, .003f, .013f}, black);
        // Normal and emergency vents finish above the roof line.
        for (int k = 0; k < 2; ++k) {
            float y = -hy + .38f + k * .3f, x = hx + .12f, r = k ? .045f : .03f,
                  top = roofZ + (k ? .18f : .42f);
            a.sweep({{hx - .1f, y, tankTop - .16f},
                     {hx + .03f, y, tankTop - .16f},
                     {x, y, tankTop - .06f},
                     {x, y, tankTop + .1f},
                     {x, y, top}},
                    r, dull, 14, 5);
            auto v = a.local(at(x, y, top));
            v.drum(r * 1.5f, r * 1.5f, -.03f, .02f, dull, 20);
            v.drum(r * 2.3f, r * 2.f, .03f, .06f, dull, 24);
            v.drum(r * 2.f, r * .5f, .06f, .1f, dull, 24);
            for (float z : {tankTop + .5f, roofZ - .4f})
                a.box({hx + .06f, y, z}, {.13f, r * 2.6f, .035f}, dull, .004f);
        }
    }

    void electrical() {
        // Output breaker cabinet with rigid conduit dropping into the slab.
        auto a = group("Breaker cabinet and conduit", power, turn(kHalfPi) * at(hy - .62f, -hx - .02f, 0));
        a.box({0, -.13f, tankTop + .47f}, {.62f, .26f, .74f}, grey, .014f);
        a.box({0, -.268f, tankTop + .47f}, {.56f, .02f, .68f}, grey, .006f);
        a.box({0, -.15f, tankTop + .85f}, {.68f, .32f, .025f}, grey, .006f);
        latch(a.local(at(0, -.278f, 0)), .2f, tankTop + .46f, 1);
        placard(a.local(at(0, -.276f, 0)), -.06f, tankTop + .67f, .2f, .14f, yellow, true);
        for (float z : {tankTop + .24f, tankTop + .72f})
            a.tube({-.285f, -.285f, z - .04f}, {-.285f, -.285f, z + .04f}, .01f, stainless, 10);
        for (int k = 0; k < 4; ++k) {
            float u = -.21f + k * .14f;
            a.tube({u, -.14f, .02f}, {u, -.14f, tankTop + .16f}, .033f, zinc, 18);
            for (float z : {slabTop + .02f, tankTop + .1f})
                a.tube({u, -.14f, z}, {u, -.14f, z + .045f}, .044f, dull, 18);
        }
        for (float z : {slabTop + .32f}) {
            a.box({0, -.098f, z}, {.6f, .03f, .042f}, dull, .003f);
            for (int k = 0; k < 4; ++k) a.box({-.21f + k * .14f, -.14f, z}, {.09f, .078f, .026f}, dull, .003f);
        }
        // Free-standing transfer switch, fed by a surface conduit run.
        auto t = group("Automatic transfer switch", power, at(hx + 1.35f, -hy + .3f, slabTop) * turn(kPi));
        t.as(pad).box({0, 0, .05f}, {1.1f, .75f, .1f}, cement, .015f);
        t.box({0, 0, 1.0f}, {.96f, .5f, 1.8f}, grey, .016f);
        t.box({0, 0, 1.915f}, {1.03f, .6f, .035f}, grey, .008f);
        auto f = t.local(at(0, -.25f, 0));
        panel(f, {0, -.022f, 1.0f}, {.88f, 1.7f}, .022f, grey);
        latch(f.local(at(0, -.024f, 0)), .33f, 1.02f, 1);
        placard(f.local(at(0, -.024f, 0)), -.12f, 1.5f, .24f, .17f, red, true);
        f.box({.12f, -.026f, 1.22f}, {.22f, .008f, .16f}, black, .004f);
        for (int k = 0; k < 3; ++k)
            f.tube({-.24f + k * .07f, -.024f, 1.22f}, {-.24f + k * .07f, -.036f, 1.22f}, .014f,
                   k == 1 ? red
                   : k    ? yellow
                          : white,
                   14);
        for (int k = 0; k < 7; ++k) f.box({-.1f, -.025f, .3f + k * .03f}, {.4f, .008f, .012f}, black, .002f);
        auto run = group("Slab conduit", power);
        float y = -hy + .3f;
        for (int k = 0; k < 3; ++k) {
            float o = y + .06f + k * .085f;
            run.sweep(
                {{hx - .3f, o, slabTop + .1f}, {hx + .3f, o, slabTop + .1f}, {hx + .92f, o, slabTop + .1f}},
                .025f, zinc, 14, 3);
            run.tube({hx + .38f, o, slabTop + .1f}, {hx + .43f, o, slabTop + .1f}, .034f, dull, 14);
        }
        run.box({hx + .4f, y + .145f, slabTop + .035f}, {.05f, .34f, .07f}, dull, .004f);
        // Green-jacketed ground lead bonded to a rod box in the slab.
        CurveSet lead;
        lead.name = "Bonding conductor";
        lead.type = CurveSet::CurveType::RoundBSpline;
        lead.part = power;
        lead.material = finish("green_thhn_jacket", {.02f, .1f, .035f}, .3f, .45f);
        std::vector<Vec3> pts{{hx - .6f, hy + .02f, tankTop - .3f},   {hx - .58f, hy + .1f, tankTop - .4f},
                              {hx - .5f, hy + .16f, slabTop + .1f},   {hx - .36f, hy + .26f, slabTop + .012f},
                              {hx - .15f, hy + .4f, slabTop + .012f}, {hx + .02f, hy + .46f, slabTop + .012f}};
        lead.add_strand(pts, std::vector<float>(pts.size(), .009f));
        asset.curves.push_back(std::move(lead));
        run.box({hx + .06f, hy + .47f, slabTop + .004f}, {.26f, .26f, .02f}, dull, .003f);
        run.tube({hx - .6f, hy - .03f, tankTop - .3f}, {hx - .6f, hy + .03f, tankTop - .3f}, .02f, stainless,
                 12);
    }

    void site() {
        auto a = group("Housekeeping pad", pad);
        Vec2 lo{-hx - 1.25f, -hy - 1.15f}, hi{hx + 2.35f, hy + 1.35f};
        slabs(a, lo, hi, slabTop, 2.9f, paving, .75f);
        // Old hydrocarbon drips below the fill and drain valves.
        for (int i = 0; i < int(5 + 16 * wear); ++i) {
            Rng r(seed.child("drip", i));
            float dx = r.normal(0, .35f), dy = r.range(.05f, .8f), s = r.range(.02f, .11f),
                  k = r.range(.6f, 1.f);
            Mesh m;
            m.default_part = pad;
            m.default_material = soot;
            Vec3 c{(i % 3 ? hx - 1.2f : -hx + 1.4f) + dx, hy + dy, slabTop + .0009f};
            m.positions.push_back(c);
            for (int j = 0; j <= 22; ++j) {
                Vec3 e = radial(j == 22 ? 0 : j * kTwoPi / 22);
                float q = s * (1 + .5f * gradient_noise(e * 2.f + Vec3(i * 3.1f)));
                m.positions.push_back(c + Vec3{e.x * q, e.y * q * k, 0});
                if (j) m.indices.insert(m.indices.end(), {0u, uint32_t(j), uint32_t(j + 1)});
            }
            a.add(m);
        }
        a.part = safety;
        for (Vec2 p : {Vec2{hi.x - .35f, hi.y - .32f},
                       {(lo.x + hi.x) * .5f + .4f, hi.y - .3f},
                       {lo.x + .35f, hi.y - .32f},
                       {lo.x + .35f, lo.y + .32f},
                       {hi.x - .35f, lo.y + .32f}}) {
            auto b = a.local(at(p.x, p.y, slabTop));
            b.drum(.13f, .115f, -.02f, .025f, cement, 28);
            b.drum(.084f, .084f, 0, 1.03f, yellow, 28);
            b.drum(.084f, .066f, 1.03f, 1.065f, yellow, 28);
            b.drum(.066f, .02f, 1.065f, 1.085f, yellow, 28);
            for (float z : {.62f, .84f}) b.drum(.0865f, .0865f, z, z + .1f, black, 28);
        }
        prepareScatter();
        shoulder(lo, hi, 1.25f);
        CutoutVolume cut;
        cut.center = {(lo.x + hi.x) * .5f, (lo.y + hi.y) * .5f, 0};
        cut.half_extents = {(hi.x - lo.x) * .5f + 1.7f, (hi.y - lo.y) * .5f + 1.7f, 2};
        cut.blend_width = 3;
        asset.cutouts.push_back(cut);
        auto& t = asset.terrain_hint;
        t.patch_radius = 26;
        t.slope_deg = 1.5f;
        t.relief_amplitude = .35f;
        t.ground_material = t.accent_material = mat_id(B::MossLichen);
        t.accent_radius = 9;
        t.grass_density = 1.4f;
        t.preferred_camera_dist = 1.9f * L;
        t.preferred_target_z = 1.8f;
    }

    void build() {
        fuel();
        enclosure();
        roof();
        silencer();
        electrical();
        site();
        // Genset and shell scale with plan area; the pad dominates total mass.
        asset.estimated_mass_kg = 720.0 * L * W + 2350.0 * .6 * (L + 3.6) * (W + 2.5);
        wrap();
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "backup_diesel_generator_enclosure";
    out.category = "structure.energy";
    Genset(out, seed, env, params).build();
    return true;
}
}  // namespace

SIERRA_DEFINE_ASSET(
    "backup_diesel_generator_enclosure", "structure.energy",
    "Sound-attenuated standby diesel genset enclosure with base tank, roof silencer and switchgear",
    generate_asset)
