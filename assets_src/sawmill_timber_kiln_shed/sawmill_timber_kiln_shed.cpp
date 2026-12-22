#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using Tint = std::function<Vec4(Vec3, Vec3)>;
constexpr Vec3 X{1, 0, 0}, Z{0, 0, 1};

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }
Mat4 turn(float a) { return Mat4::rotation_z(a); }
Vec3 polar(float a, float r = 1, float z = 0) { return {r * std::cos(a), r * std::sin(a), z}; }
Vec4 mix(Vec4 a, Vec4 b, float t) { return a * (1 - t) + b * t; }
Vec4 gain(Vec4 a, float g) { return a * std::max(0.f, g); }
Vec4 grey(Vec3 rgb, float nir) { return {rgb, nir}; }

// Rain gathers into runs a few centimetres wide. Stretch the noise along the fall.
float streaks(Vec3 p, float width, float fall) {
    return fbm(Vec3{p.x / width, p.y / width, p.z / fall}, 3);
}

// Box with independent divisions, for faces that carry baked staining.
Mesh plate_box(Vec3 size, std::array<int, 3> cuts, MaterialId mat, PartId part) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    Vec3 h = size * .5f;
    for (int i = 0; i < 3; i++)
        for (float s : {-1.f, 1.f}) {
            int j = (i + 1) % 3, k = (i + 2) % 3, nj = cuts[j], nk = cuts[k];
            uint32_t base = m.positions.size();
            for (int b = 0; b <= nk; b++)
                for (int a = 0; a <= nj; a++) {
                    Vec3 p, n;
                    p[i] = s * h[i];
                    p[j] = h[j] * (2.f * a / nj - 1);
                    p[k] = h[k] * (2.f * b / nk - 1);
                    n[i] = s;
                    m.positions.push_back(p);
                    m.normals.push_back(n);
                    m.uvs.push_back({p[j], p[k]});
                    if (a == nj || b == nk) continue;
                    uint32_t q = base + b * (nj + 1) + a, r = q + nj + 1;
                    if (s > 0)
                        m.indices.insert(m.indices.end(), {q, q + 1, r + 1, q, r + 1, r});
                    else
                        m.indices.insert(m.indices.end(), {q, r + 1, q + 1, q, r, r + 1});
                }
        }
    geom_ops::compute_tangents(m);
    return m;
}

// Revolve an (r, z) profile listed bottom to top along the outside. Normals break at hard corners.
Mesh lathe(const std::vector<Vec2>& rz, int sides, MaterialId mat, PartId part) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    auto edge = [&](size_t i) {
        Vec2 d = rz[i + 1] - rz[i];
        return d * (1 / std::max(1e-6f, length(d)));
    };
    for (size_t i = 0; i + 1 < rz.size(); i++) {
        Vec2 e = edge(i), lo = e, hi = e;
        if (i && dot(edge(i - 1), e) > .8f) lo = lo + edge(i - 1);
        if (i + 2 < rz.size() && dot(edge(i + 1), e) > .8f) hi = hi + edge(i + 1);
        uint32_t base = m.positions.size();
        for (int k = 0; k <= sides; k++) {
            float u = float(k) / sides;
            Vec3 d = polar(k == sides ? 0 : u * kTwoPi);
            for (int t : {0, 1}) {
                Vec2 p = rz[i + t], w = t ? hi : lo;
                m.positions.push_back(d * p.x + Z * p.y);
                m.normals.push_back(normalize(d * w.y - Z * w.x));
                m.uvs.push_back({u, p.y});
            }
            uint32_t q = base + 2 * k;
            if (k < sides) m.indices.insert(m.indices.end(), {q, q + 2, q + 3, q, q + 3, q + 1});
        }
    }
    geom_ops::compute_tangents(m);
    return m;
}

Mesh barrel(float r, float z0, float z1, int sides, int rows, MaterialId mat, PartId part) {
    std::vector<Vec2> rz;
    for (int i = 0; i <= rows; i++) rz.push_back({r, lerpf(z0, z1, float(i) / rows)});
    return lathe(rz, sides, mat, part);
}

Mesh stain(Mesh m, const Mat4& world, const Tint& tint) {
    m.vertex_albedo.reserve(m.positions.size());
    for (size_t i = 0; i < m.positions.size(); i++)
        m.vertex_albedo.push_back(
            tint(world.transform_point(m.positions[i]), normalize(world.transform_vector(m.normals[i]))));
    return m;
}

// Enamel over steel. Rust starts in chips, then runs below them.
Vec4 chipped(Vec3 p, Vec4 coat, float wear, float bias = 0) {
    float broad = fbm(p * .9f + Vec3(5.2f), 3), run = streaks(p, .09f, 1.7f);
    float chip = fbm(p * 5.5f, 4) + .22f * broad + bias;
    Vec4 c = gain(coat, 1 + .2f * broad + .08f * run);
    c = mix(c, {.14f, .118f, .088f, .17f}, saturate(wear * (.14f + .4f * broad + .75f * run)));
    c = mix(c, {.24f, .105f, .042f, .22f}, saturate(wear * 1.3f * (run + .5f * broad - .12f)));
    float edge = .52f - .2f * wear;
    return mix(c, {.15f, .055f, .022f, .17f}, smoothstep(edge, edge + .05f, chip));
}

struct Brush {
    Mesh* mesh;
    PartId part = 0;
    Mat4 frame{};
    Brush in(const Mat4& xf) const { return {mesh, part, frame * xf}; }
    Brush as(PartId id) const { return {mesh, id, frame}; }
    void add(const Mesh& m, const Mat4& xf = {}, float tint = 0) const {
        geom_ops::append_mesh(*mesh, m, frame * xf, tint);
    }
    void box(Vec3 c, Vec3 size, MaterialId mat, float bevel = 0, float tint = 0) const {
        add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), Mat4::translation(c), tint);
    }
    void drum(float r0, float r1, float z0, float z1, MaterialId mat, int sides = 24) const {
        add(geom_ops::make_cylinder(r0, r1, z1 - z0, sides, 1, mat, part), at(0, 0, z0));
    }
    void pipe(Vec3 a, Vec3 b, float r, MaterialId mat, int sides = 8) const {
        auto f = Basis::from_normal(b - a);
        in(Mat4::from_basis(f.tangent, f.bitangent, f.normal, a)).drum(r, r, 0, length(b - a), mat, sides);
    }
    // Local X follows the member. Local Z stays as close to vertical as the member allows.
    Brush along(Vec3 a, Vec3 b) const {
        Vec3 u = normalize(b - a), v = normalize(cross(std::abs(u.z) > .999f ? X : Z, u));
        return in(Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f));
    }
    void bar(Vec3 a, Vec3 b, float w, float h, MaterialId mat, float bevel = 0) const {
        along(a, b).box({}, {length(b - a), w, h}, mat, bevel);
    }
    // Rolled wide-flange section, depth measured along local Z.
    void wide(Vec3 a, Vec3 b, float depth, float width, float web, float flange, MaterialId mat) const {
        auto s = along(a, b);
        float len = length(b - a);
        s.box({}, {len, web, depth - 2 * flange}, mat);
        for (float k : {-1.f, 1.f}) s.box({0, 0, k * (depth - flange) * .5f}, {len, width, flange}, mat);
    }
    // Pipe run with long-radius elbows at the interior corners.
    void elbowed(const std::vector<Vec3>& pts, float r, float bend, MaterialId mat, int sides = 14) const {
        std::vector<SweepKnot> path{{pts.front()}};
        for (size_t i = 1; i + 1 < pts.size(); i++) {
            Vec3 in = pts[i - 1] - pts[i], out = pts[i + 1] - pts[i];
            float cut = std::min({bend, .48f * length(in), .48f * length(out)});
            Vec3 a = pts[i] + normalize(in) * cut, b = pts[i] + normalize(out) * cut;
            for (int k = 0; k <= 6; k++) {
                float t = k / 6.f;
                path.push_back({lerp(lerp(a, pts[i], t), lerp(pts[i], b, t), t)});
            }
        }
        path.push_back({pts.back()});
        std::vector<Vec2> ring;
        for (int i = 0; i < sides; i++) {
            Vec3 d = polar(kTwoPi * i / sides, r);
            ring.push_back({d.x, d.y});
        }
        SweepOptions o;
        o.up = std::abs(normalize(pts[1] - pts[0]).z) > .9f ? X : Z;
        o.steps_per_span = 1;
        o.cap_ends = true;
        o.material = mat;
        o.part = part;
        add(geom_ops::sweep_profile(ring, path, o));
    }
    void railing(const std::vector<Vec3>& pts, MaterialId mat, bool toe = true, float pitch = 1.4f) const {
        for (size_t i = 0; i + 1 < pts.size(); i++) {
            Vec3 a = pts[i], b = pts[i + 1];
            int n = std::max(1, int(std::ceil(length(b - a) / pitch)));
            for (int k = i ? 1 : 0; k <= n; k++) {
                Vec3 p = lerp(a, b, float(k) / n);
                pipe(p, p + Z * 1.07f, .021f, mat);
            }
            for (float z : {.55f, 1.07f}) pipe(a + Z * z, b + Z * z, z > 1 ? .024f : .019f, mat);
            if (toe) bar(a + Z * .06f, b + Z * .06f, .008f, .1f, mat);
        }
    }
    // Local -Y faces the climber. Hoops start above head height.
    void ladder(float lo, float hi, MaterialId mat, bool cage = true) const {
        for (float s : {-.24f, .24f}) {
            box({s, -.2f, (lo + hi + 1.05f) / 2}, {.016f, .065f, hi - lo + 1.05f}, mat);
            for (float z = lo + .5f; z < hi; z += 2.1f) box({s, -.09f, z}, {.04f, .2f, .05f}, mat);
        }
        int n = int((hi - lo) / .3f);
        for (int i = 1; i <= n; i++) {
            float z = lo + i * (hi - lo) / n;
            pipe({-.24f, -.2f, z}, {.24f, -.2f, z}, .0125f, mat, 6);
        }
        if (!cage) return;
        auto hoop = [](int i, float z) {
            float a = kPi * (i / 12.f - 1);
            return Vec3{.35f * std::cos(a), -.52f + .37f * std::sin(a), z};
        };
        int rings = std::max(1, int(std::round((hi - lo - 1.3f) / 1.1f)));
        for (int r = 0; r <= rings; r++) {
            float z = lerpf(lo + 2.3f, hi + 1.f, float(r) / rings);
            for (int i = 0; i < 12; i++) bar(hoop(i, z), hoop(i + 1, z), .008f, .05f, mat);
            for (int i : {0, 12}) bar(hoop(i, z), {i ? .24f : -.24f, -.2f, z}, .008f, .05f, mat);
        }
        for (int i : {1, 4, 6, 8, 11}) {
            Vec3 p = hoop(i, (lo + hi + 3.3f) / 2);
            box(p, {.03f, .012f, hi - lo - 1.3f}, mat);
        }
    }
};

struct Site {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float wear = saturate(.65f * env.weathering + .35f * env.age);
    // Deques keep the open brushes valid while further groups are added.
    std::deque<Mesh> work;
    std::deque<InstanceGroup> stock;

    Site(AssetGeometry& a, Seed s, const EnvState& e, const AssetParams& p) : asset(a), seed(s), env(e), params(p) {}

    Brush group(const char* name, PartId part, const Mat4& frame = {}) {
        auto& m = work.emplace_back();
        m.name = name;
        return {&m, part, frame};
    }
    InstanceGroup& repeated(Prototype p) {
        auto& g = stock.emplace_back();
        g.prototype_index = asset.add_prototype(std::move(p));
        return g;
    }
    InstanceState toned(float tone, float weathering = 0) const {
        InstanceState s;
        s.tint_scale = Vec3(tone);
        s.nir_scale = tone;
        s.weathering = weathering;
        return s;
    }
    MaterialId finish(const char* name, B from, Vec3 rgb, float nir, float rough, float metal, D detail,
                      Vec3 dirt = {.07f, .056f, .041f}) {
        auto m = asset.custom_materials.get(mat_id(from));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        m.micro_detail = detail;
        m.weathering_tint = dirt;
        return asset.custom_materials.register_material(m);
    }
    // Subdivided box whose faces are tinted in asset space.
    void coat(const Brush& b, Vec3 c, Vec3 size, float step, MaterialId mat, const Tint& tint) {
        std::array<int, 3> cuts;
        for (int i = 0; i < 3; i++) cuts[i] = std::max(1, int(std::ceil(size[i] / step)));
        Mat4 local = b.frame * Mat4::translation(c);
        geom_ops::append_mesh(*b.mesh, stain(plate_box(size, cuts, mat, b.part), local, tint), local);
    }
    // Height field over a rectangle. The callback returns elevation and sets color and wetness.
    using Relief = std::function<float(Vec2, Vec4&, float&)>;
    void surface(const char* name, PartId part, MaterialId mat, Vec2 lo, Vec2 hi, float step, const Relief& relief) {
        auto& m = work.emplace_back();
        m.name = name;
        m.default_part = part;
        m.default_material = mat;
        int nx = int(std::ceil((hi.x - lo.x) / step)), ny = int(std::ceil((hi.y - lo.y) / step));
        for (int j = 0; j <= ny; j++)
            for (int i = 0; i <= nx; i++) {
                Vec2 p{lerpf(lo.x, hi.x, float(i) / nx), lerpf(lo.y, hi.y, float(j) / ny)};
                Vec4 color;
                SurfaceAttrs a;
                float z = relief(p, color, a.moisture);
                m.positions.push_back({p.x, p.y, z});
                m.uvs.push_back(p);
                m.vertex_albedo.push_back(color);
                m.attrs.push_back(a);
                uint32_t q = j * (nx + 1) + i, r = q + nx + 1;
                if (i < nx && j < ny) m.indices.insert(m.indices.end(), {q, q + 1, r + 1, q, r + 1, r});
            }
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);
    }
    // Depth inside a rectangle, eroded so traffic and washed-in soil break the straight edge.
    static float verge(Vec2 p, Vec2 lo, Vec2 hi, float ragged) {
        float d = std::min({p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y});
        return d + ragged * (fbm({p.x * .62f, p.y * .62f, 2.7f}, 4) - .35f);
    }
    // Washed-in soil thins out across the margin, over a surface that dives below grade.
    static Vec4 margin(Vec4 c, Vec2 p, float d) {
        Vec3 q{p.x, p.y, 0};
        float grit = fbm(q * 3.3f, 3);
        c = mix(c, gain({.15f, .124f, .093f, .185f}, 1 + .5f * grit), smoothstep(2.f, .8f, d + 1.1f * fbm(q * 1.2f, 3)));
        return mix(c, gain({.106f, .073f, .044f, .165f}, 1 + .3f * grit), smoothstep(1.1f, .4f, d + .5f * grit));
    }
    static float feather(float d) { return .012f * smoothstep(0, .8f, d) - .16f * smoothstep(.6f, -.5f, d); }
    std::array<InstanceGroup*, 5> stones{};
    std::array<InstanceGroup*, 4> weeds{};
    void aggregate(PartId part, std::array<B, 2> kinds = {B::SierraGranite, B::GravelRoad}) {
        for (int i = 0; i < 5; i++) {
            RockOptions o;
            o.subdivisions = 1;
            o.part = part;
            o.material = mat_id(kinds[i % 2]);
            Prototype p;
            p.name = "Crushed stone";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", i), Vec3(1), o));
            stones[i] = &repeated(std::move(p));
        }
    }
    void stone(Rng& r, Vec3 p, float size, float tone = 1) {
        int kind = r.range_int(0, 4);
        float yaw = r.uniform() * kTwoPi, sy = r.range(.55f, 1.f), sz = r.range(.4f, .75f);
        float shade = tone * r.range(.5f, 1.1f);
        stones[kind]->add(Mat4::translation(p + Z * (.2f * size)) * turn(yaw) *
                              Mat4::scale({size, sy * size, sz * size}),
                          toned(shade));
    }
    void sprouts(PartId part) {
        // Cured stems dominate outside the growing season.
        float live = saturate(.12f + .5f * env.moisture + .7f * (1 - 2.6f * std::abs(env.season - .4f)));
        for (int i = 0; i < 4; i++) {
            Prototype p;
            p.name = "Volunteer weed clump";
            p.curves.resize(2);
            for (int k : {0, 1}) {
                p.curves[k].part = part;
                p.curves[k].material = mat_id(k ? B::LiveGrass : B::DryGrass);
            }
            for (int j = 0; j < 64; j++) {
                Rng r(seed.child("weed", i).child("blade", j));
                Vec2 d = r.disk();
                Vec3 out{d.x, d.y, 0}, root = out * .06f - Z * .02f;
                float h = r.range(.12f, .4f), w = r.range(.0016f, .0036f), tone = r.range(-.8f, .7f);
                Vec3 tip = root + (out * .7f + Z * (1 - .5f * length(d))) * h;
                p.curves[r.chance(live)].add_strand({root, lerp(root, tip, .5f) + Z * (.14f * h), tip},
                                                    {w, .8f * w, .0002f}, tone);
            }
            weeds[i] = &repeated(std::move(p));
        }
    }
    void weed(Rng& r, Vec3 p, float size) {
        if (r.chance(env.burn_severity)) return;
        int kind = r.range_int(0, 3);
        float yaw = r.uniform() * kTwoPi, tall = size * r.range(.7f, 1.25f) * (1 - .5f * env.snow_load);
        weeds[kind]->add(Mat4::translation(p) * turn(yaw) * Mat4::scale({size, size, tall}),
                         toned(r.range(.7f, 1.1f)));
    }
    void grade(Vec2 lo, Vec2 hi, float z, float camera, float target) {
        CutoutVolume pad;
        pad.center = {(lo.x + hi.x) / 2, (lo.y + hi.y) / 2, 0};
        pad.half_extents = {(hi.x - lo.x) / 2, (hi.y - lo.y) / 2, 1};
        pad.target_z = z;
        pad.blend_width = 4;
        asset.cutouts.push_back(pad);
        auto& t = asset.terrain_hint;
        t.patch_radius = 1.9f * std::max(hi.x - lo.x, hi.y - lo.y);
        t.accent_material = t.ground_material;
        t.accent_radius = .5f * length(hi - lo);
        t.relief_amplitude = .4f;
        t.slope_deg = 1;
        t.grass_density = .9f;
        t.preferred_camera_dist = camera;
        t.preferred_target_z = target;
    }
    void deliver(double mass) {
        for (auto& m : work)
            if (!m.empty()) asset.meshes.push_back(std::move(m));
        for (auto& g : stock)
            if (g.count()) asset.instances.push_back(std::move(g));
        geom_ops::populate_surface_attrs(asset);
        for (auto& m : asset.meshes) {
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
            m.vertex_albedo.shrink_to_fit();
        }
        asset.estimated_mass_kg = mass;
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }
};

constexpr float kEave = 4.95f, kPitch = .36f, kWing = 3.3f, kOver = .55f;

struct Sawmill : Site {
    using Site::Site;
    float hx = clampf(params.get_float("length", 22) * .5f, 9.5f, 15);
    float hy = clampf(params.get_float("width", 12) * .5f, 5, 8);
    float ridge = kEave + hy * kPitch;
    int packs = std::clamp(int(params.get_float("lumber_packs", 11)), 0, 14);
    Vec3 cyclone{-hx + 1.35f, 1.9f, 0};
    Vec3 bin{-hx - 2.05f, 1.9f, 0};

    PartId sill = asset.register_part("Concrete stem wall", "building.foundation");
    PartId wall = asset.register_part("Corrugated steel cladding", "building.wall");
    PartId roof = asset.register_part("Corrugated steel roof", "building.roof");
    PartId timber = asset.register_part("Timber frame and trusses", "building.framing");
    PartId doors = asset.register_part("Kiln and service doors", "building.door");
    PartId vents = asset.register_part("Kiln roof vents", "building.ventilation");
    PartId dust = asset.register_part("Cyclone and spiral duct", "industrial.dust_collector");
    PartId hopper = asset.register_part("Sawdust hopper bin", "industrial.bin");
    PartId deck = asset.register_part("Log deck and head rig", "industrial.machinery");
    PartId logs = asset.register_part("Sawlogs", "industrial.stock");
    PartId lumber = asset.register_part("Stickered lumber", "industrial.stock");
    PartId glass = asset.register_part("Window glazing", "building.glass");
    PartId yard = asset.register_part("Gravel yard", "ground.gravel");
    PartId waste = asset.register_part("Sawdust and slabs", "ground.sawdust");
    PartId grass = asset.register_part("Yard weeds", "vegetation.grass");

    MaterialId zinc = finish("sheet_zinc", B::GalvanizedSteel, {.21f, .218f, .22f}, .17f, .68f, .4f, D::LimeMortar,
                             {.17f, .085f, .04f});
    MaterialId oxide = finish("sheet_oxide", B::RustedSteel, {.19f, .075f, .03f}, .19f, .82f, .08f, D::LimeMortar,
                              {.14f, .055f, .022f});
    MaterialId bright = finish("cyclone_zinc", B::GalvanizedSteel, {.4f, .415f, .42f}, .28f, .36f, .88f,
                               D::CorrugatedMetal, {.2f, .15f, .1f});
    MaterialId steel = finish("mill_steel", B::StandingSeamSteel, {.1f, .1f, .097f}, .14f, .58f, .35f, D::LimeMortar,
                              {.16f, .065f, .025f});
    MaterialId green = finish("machine_green", B::StandingSeamSteel, {.035f, .13f, .07f}, .25f, .5f, 0, D::LimeMortar);
    MaterialId yellow = finish("guard_yellow", B::StandingSeamSteel, {.6f, .33f, .025f}, .56f, .48f, 0, D::None);
    MaterialId red = finish("door_red", B::StandingSeamSteel, {.22f, .045f, .03f}, .34f, .62f, 0, D::LimeMortar);
    MaterialId white = finish("frame_white", B::StandingSeamSteel, {.5f, .49f, .44f}, .5f, .6f, 0, D::LimeMortar);
    MaterialId black = finish("yard_rubber", B::AsphaltWeathered, {.025f, .024f, .023f}, .03f, .8f, 0, D::None);
    MaterialId concrete = finish("stem_concrete", B::CastConcrete, {.23f, .22f, .19f}, .25f, .84f, 0, D::LimeMortar);
    MaterialId post = finish("frame_timber", B::WeatheredTimber, {.19f, .135f, .085f}, .33f, .82f, 0, D::WoodGrain);
    MaterialId board = finish("gable_board", B::WeatheredTimber, {.215f, .175f, .13f}, .33f, .84f, 0, D::WoodGrain);
    MaterialId loose = finish("saw_dust", B::GravelRoad, {.46f, .33f, .185f}, .5f, .95f, 0, D::SoilGravel);
    MaterialId stony = finish("mill_gravel", B::GravelRoad, {.18f, .16f, .135f}, .22f, .92f, 0, D::SoilGravel);
    MaterialId dark = mat_id(B::DarkInterior), pane = mat_id(B::ArchitecturalGlass);
    MaterialId sawn = finish("sawn_softwood", B::PonderosaSapwood, {.46f, .31f, .16f}, .52f, .74f, 0, D::LimeMortar);
    MaterialId endgrain = finish("board_end", B::PonderosaSapwood, {.4f, .27f, .14f}, .48f, .85f, 0, D::LimeMortar);
    MaterialId bark = finish("sawlog_bark", B::PonderosaBarkOuter, {.13f, .085f, .057f}, .2f, .92f, 0, D::LimeMortar);
    MaterialId butt = finish("sawlog_butt", B::PonderosaSapwood, {.45f, .31f, .17f}, .5f, .85f, 0, D::LimeMortar);

    InstanceGroup* bolts = nullptr;
    InstanceGroup* screws = nullptr;

    // Flat-sawn figure: growth rings meet the face as long nested arches.
    static Vec4 grain(Vec3 p, int k) {
        float v = p.y / .14f + .5f, z = 7.3f * k;
        float bow = .5f + .32f * std::sin(p.x * 1.1f + k) + .12f * fbm({p.x * .8f, 1, z}, 2);
        float d = std::abs(v - bow) + .1f * fbm({p.x * 1.4f, v * 3, z}, 3);
        float ring = std::pow(.5f + .5f * std::sin(26 * d * (1 + .4f * d) + 3 * k), 2.f);
        float fiber = gradient_noise({p.x * 5, v * 9 + 40 * p.z, z}) + .5f * gradient_noise({p.x * 12, v * 23, z});
        Vec3 c = lerp({.5f, .345f, .185f}, {.33f, .19f, .083f}, .55f * ring) * (1 + .3f * fiber);
        for (int i = 0; i < 4; i++) {
            float a = 4.9f * (hash_float(uint32_t(i + 17 * k)) - .5f), b = hash_float(uint32_t(i + 91 * k + 40));
            c = lerp(c, {.15f, .075f, .035f}, smoothstep(.032f, .012f, std::hypot(p.x - a, p.y - .1f * (b - .5f))));
        }
        return {c, 1.25f * luminance(c) + .05f};
    }
    // Plated bark with cracks along the stem. Skidding scuffs through to pale cambium.
    static Vec4 barkTone(Vec3 d, float x, float crack, float key) {
        Vec3 q{4.2f * d.x, 4.2f * d.y, .85f * x + key};
        float flake = fbm(q * 3.2f, 3);
        Vec3 c = lerp({.165f, .083f, .042f}, {.042f, .021f, .011f}, crack) * (1 + .6f * flake);
        c = lerp(c, Vec3{.34f, .205f, .105f} * (1 + .3f * flake), smoothstep(.3f, .4f, fbm(q * .75f + Vec3(9), 3)));
        return {c, 1.4f * luminance(c) + .04f};
    }
    static Vec4 buttTone(Vec2 p, float key) {
        float r = length(p - Vec2{.06f, -.04f}), a = std::atan2(p.y, p.x);
        float wob = r + .05f * fbm({p.x * 3, p.y * 3, key}, 3);
        Vec3 c = lerp({.5f, .345f, .19f}, {.34f, .2f, .1f}, .5f * std::pow(.5f + .5f * std::sin(wob * 27), 2.f));
        c = lerp(c, {.31f, .165f, .085f}, .55f * smoothstep(.55f, .42f, wob));
        c = lerp(c, {.06f, .035f, .02f}, .75f * smoothstep(.86f, 1.f, std::sin(a * 5 + 1.5f * std::sin(a * 3) + key)) * smoothstep(.95f, .2f, r));
        c = lerp(c, {.06f, .038f, .026f}, smoothstep(.9f, .97f, length(p)));
        return {c, 1.2f * luminance(c) + .05f};
    }

    // Lapped sheets. Rust takes hold at fastener rows, laps and cut edges, then washes downhill.
    void cladding(const char* name, PartId part, const Mat4& xf, float span, float run, float age, Seed key,
                  const std::function<float(float)>& top = {}) {
        auto a = group(name, part);
        int n = std::max(1, int(std::round(span / .92f)));
        float w = span / n;
        int waves = std::max(1, int(std::round(w / .092f)));
        float pitch = w / waves;
        for (int i = 0; i < n; i++) {
            Rng r(key.child("sheet", i));
            float decay = saturate(age * r.range(.45f, 1.45f)), tone = r.range(.8f, 1.14f), slip = r.range(-.025f, .025f), lift = r.uniform();
            if (part == roof && r.chance(.22f * env.wind_damage)) continue;
            float u0 = (i + .5f) * w - span / 2;
            Mesh m = geom_ops::make_corrugated_sheet(w + .045f, run, .0095f, pitch, 0, waves * 6, std::max(4, int(run / .32f)), zinc, part);
            Mat4 local = xf * at(u0, run / 2, .0022f * (i % 2));
            Vec3 shift = r.unit_sphere() * 40;
            m.vertex_albedo.resize(m.positions.size());
            m.face_materials.resize(m.triangle_count(), zinc);
            std::vector<float> rusted(m.positions.size());
            for (size_t k = 0; k < m.positions.size(); k++) {
                Vec3& p = m.positions[k];
                float v = p.y / run + .5f, along = v * run;
                if (top) {
                    p.y = v * top(u0 + p.x) - run / 2;
                    along = p.y + run / 2;
                }
                p.y += slip * (1 - v);
                Vec3 q = shift + Vec3{p.x * 7, along * .8f, 0};
                float wash = fbm(q, 4), blotch = fbm(shift + Vec3{p.x * 1.2f, along * .5f, 3}, 3);
                float row = std::abs(along / 1.35f - std::round(along / 1.35f)) * 1.35f;
                float lap = smoothstep(w / 2 - .1f, w / 2, std::abs(p.x)), toe = smoothstep(.5f, 0, along);
                float rust = decay * (.52f + 1.5f * wash + 1.1f * blotch + .35f * lap + .4f * toe + .25f * smoothstep(.09f, 0, row));
                rusted[k] = rust;
                Vec4 c = gain(grey({.205f, .214f, .217f}, .17f), tone * (1 + .3f * wash + .22f * blotch));
                c = mix(c, grey({.18f, .158f, .128f}, .185f), saturate(decay * (.3f + wash)));
                Vec4 iron = mix(grey({.22f, .095f, .037f}, .21f), grey({.105f, .046f, .024f}, .13f), saturate(.45f + 1.6f * fbm(q * 2.3f, 3)));
                m.vertex_albedo[k] = mix(c, gain(iron, tone), smoothstep(.46f, .78f, rust));
                if (lift < .07f * wear + .3f * env.wind_damage) p.z += .13f * smoothstep(.7f, 0, along) * smoothstep(-w / 2, w / 2, p.x);
            }
            for (size_t f = 0; f < m.triangle_count(); f++) {
                float t = (rusted[m.indices[3 * f]] + rusted[m.indices[3 * f + 1]] + rusted[m.indices[3 * f + 2]]) / 3;
                if (t > .62f) m.face_materials[f] = oxide;
            }
            geom_ops::compute_normals(m);
            geom_ops::compute_tangents(m);
            geom_ops::append_mesh(*a.mesh, m, local);
            for (float z = .06f; z < run - .04f; z += 1.35f)
                for (int j = 1; j < waves; j += 3) {
                    float x = (j + .25f) * pitch - w / 2;
                    if (top && z > top(u0 + x) - .08f) continue;
                    if (screws) screws->add(local * at(x, z - run / 2 + slip, .0105f), toned(r.range(.6f, 1.1f), decay));
                }
        }
    }

    void timbers() {
        auto a = group("Posts and plates", timber);
        auto f = group("Pad footings", sill);
        auto s = group("Steel shoes", timber);
        std::vector<float> frames;
        int n = int(std::round(2 * hx / 3.7f));
        for (int i = 0; i <= n; i++) frames.push_back(-hx + .15f + (2 * hx - .3f) * i / n);
        for (size_t i = 0; i < frames.size(); i++) {
            float x = frames[i];
            bool open = x > kWing - .3f;
            Rng r(seed.child("frame", i));
            for (float e : {-1.f, 1.f}) {
                float y = e * (hy - .16f), tone = r.range(-.5f, .5f);
                a.box({x, y, kEave / 2}, {.27f, .27f, kEave - .1f}, post, .014f, tone);
                f.box({x, y, -.12f}, {.62f, .62f, .74f}, concrete, .03f);
                s.box({x, y, .36f}, {.29f, .29f, .32f}, steel);
                for (float z : {.29f, .43f})
                    for (float k : {-1.f, 1.f}) bolts->add(at(x + k * .146f, y, z) * Mat4::rotation_y(k * kHalfPi));
                // Knee braces up to the tie and wall plate.
                a.bar({x, y - e * .1f, kEave - 1.35f}, {x, y - e * 1.25f, kEave - .2f}, .14f, .17f, post, .008f);
                if (open)
                    for (float k : {-1.f, 1.f})
                        if (std::abs(x + k * 1.2f) < hx) a.bar({x + k * .1f, y, kEave - 1.3f}, {x + k * 1.2f, y, kEave - .22f}, .13f, .16f, post, .008f);
                // Rafters and web members.
                a.bar({x, e * (hy + kOver - .04f), kEave - (kOver - .04f) * kPitch + .02f}, {x, 0, ridge + .02f}, .12f, .26f, post, .008f);
                a.bar({x, e * hy * .5f, kEave + .1f}, {x, e * hy * .5f, kEave + hy * .5f * kPitch - .1f}, .12f, .16f, post, .006f);
                a.bar({x, e * hy * .5f, kEave + .1f}, {x, e * .1f, ridge - .22f}, .11f, .15f, post, .006f);
                for (float v : {.5f, .98f}) s.box({x, e * hy * v * .985f, kEave + .02f}, {.142f, .36f, .3f}, steel);
            }
            a.box({x, 0, kEave}, {.14f, 2 * hy - .1f, .28f}, post, .01f, r.range(-.4f, .4f));
            a.box({x, 0, (kEave + ridge) / 2}, {.13f, .17f, ridge - kEave - .1f}, post, .008f);
            s.box({x, 0, ridge - .14f}, {.15f, .44f, .22f}, steel);
        }
        for (float e : {-1.f, 1.f}) {
            a.box({0, e * (hy - .16f), kEave - .06f}, {2 * hx, .2f, .32f}, post, .01f);
            for (int k = 0; k < 7; k++) {
                float y = e * (hy + kOver - .12f) * (1 - k / 6.6f);
                a.in(at(0, y, kEave + (hy - std::abs(y)) * kPitch + .175f) * Mat4::rotation_x(-e * std::atan(kPitch))).box({}, {2 * hx + .7f, .07f, .11f}, post);
            }
        }
        // Weatherboards close the gable over the open bay, with gaps where they have shrunk.
        Rng r(seed.child("gable"));
        for (float y = -hy + .12f; y < hy - .05f; y += .206f) {
            float top = kEave + (hy - std::abs(y)) * kPitch + .06f, low = kEave - .22f + r.range(-.025f, .02f);
            float tone = r.range(-1, .8f), tilt = r.range(-.006f, .006f), width = r.range(.182f, .2f);
            if (r.chance(.04f + .3f * env.wind_damage)) continue;
            a.in(at(hx + .02f, y, (top + low) / 2) * Mat4::rotation_x(tilt)).box({}, {.026f, width, top - low}, board, .003f, tone);
        }
        for (float e : {-1.f, 1.f})
            for (float g : {-1.f, 1.f})
                a.bar({g * (hx + .37f), e * (hy + kOver), kEave - kOver * kPitch + .16f}, {g * (hx + .37f), 0, ridge + .16f}, .035f, .23f, board, .004f);
    }

    void envelope() {
        float slope = std::atan(kPitch), len = (hy + kOver) * std::hypot(1.f, kPitch);
        for (int s : {-1, 1}) {
            Mat4 xf = at(0, 0, ridge + .245f) * turn(s > 0 ? kPi : 0) * Mat4::rotation_x(slope) * at(0, -len, 0);
            cladding(s > 0 ? "South roof slope" : "North roof slope", roof, xf, 2 * hx + .8f, len, .55f + .5f * wear, seed.child("slope", s + 1));
        }
        auto cap = group("Ridge flashing", roof, at(0, 0, ridge + .28f));
        for (float e : {-1.f, 1.f})
            for (int i = 0; i < 10; i++) {
                float w = (2 * hx + .84f) / 10;
                cap.in(at((i - 4.5f) * w, e * .16f, -.05f) * Mat4::rotation_x(-e * slope)).box({}, {w + .03f, .36f, .004f + .002f * (i % 2)}, zinc);
            }
        // Stem wall and enclosed kiln section.
        float left = -hx, right = kWing, mid = (left + right) / 2, span = right - left, base = .55f;
        auto f = group("Stem walls", sill);
        auto pour = [&](Vec3 p, Vec3 n) {
            Vec4 c = gain(grey({.24f, .228f, .198f}, .26f), 1 + .4f * fbm(p * 1.6f, 3));
            c = mix(c, grey({.17f, .09f, .045f}, .18f), saturate(wear * 1.1f * streaks(p, .13f, .7f)));
            return mix(c, grey({.09f, .075f, .055f}, .13f), .8f * smoothstep(.34f, .03f, p.z + .2f * fbm(p * 2.5f, 3)));
        };
        struct Hole {
            float x, w;
        };
        std::array<Hole, 3> gates{{{-8.35f, 3.3f}, {-4.05f, 3.3f}, {.35f, 1.f}}};
        for (int s : {-1, 1}) {
            float y = s * hy, from = left;
            auto run = [&](float a, float b, int k) {
                if (b - a < .1f) return;
                coat(f, {(a + b) / 2, y - s * .1f, base / 2 - .25f}, {b - a, .24f, base + .5f}, .12f, concrete, pour);
                Mat4 xf = at((a + b) / 2, y + s * .035f, base - .04f) * turn(s > 0 ? kPi : 0) * Mat4::rotation_x(kHalfPi);
                cladding("Eave wall sheeting", wall, xf, b - a, kEave - base - .02f, .35f + .5f * wear, seed.child("eave", 10 * (s + 1) + k));
            };
            if (s > 0)
                for (int k = 0; k < 3; k++) {
                    run(from, gates[k].x - gates[k].w / 2, k);
                    from = gates[k].x + gates[k].w / 2;
                    float h = k == 2 ? 2.25f : 3.95f;
                    Mat4 xf = at(gates[k].x, y + .035f, h) * turn(kPi) * Mat4::rotation_x(kHalfPi);
                    cladding("Door header sheeting", wall, xf, gates[k].w, kEave - h - .06f, .35f + .5f * wear, seed.child("header", k));
                }
            run(from, right, 9);
        }
        // Gables: full height at the bin end, partition wall at the open bay.
        for (int g : {0, 1}) {
            float x = g ? right : left;
            coat(f, {x + (g ? -.1f : .1f), 0, base / 2 - .25f}, {.24f, 2 * hy, base + .5f}, .12f, concrete, pour);
            Mat4 xf = at(x + (g ? .035f : -.035f), 0, base - .04f) * turn(g ? kHalfPi : -kHalfPi) * Mat4::rotation_x(kHalfPi);
            float tall = ridge - base + .1f;
            cladding("Gable sheeting", wall, xf, 2 * hy, tall, .4f + .5f * wear, seed.child("gable_sheet", g), [tall](float u) { return tall - std::abs(u) * kPitch; });
        }
        auto in = group("Kiln interior", timber);
        in.box({mid, -1.2f, kEave / 2}, {span - .3f, 2 * hy - 2.8f, kEave - .1f}, dark);
        in.box({mid, 0, kEave - .16f}, {span - .3f, 2 * hy - .4f, .06f}, dark);
        for (float x : {left + .2f, -6.3f, -2.f, right - .2f}) in.box({x, hy - .95f, kEave / 2}, {.12f, 1.6f, kEave - .2f}, dark);

        doorway(gates[0].x, gates[0].w, 0);
        doorway(gates[1].x, gates[1].w, 1);
        auto d = group("Service door", doors, at(gates[2].x, hy + .02f, 0) * turn(kPi));
        d.box({0, .03f, 1.16f}, {.92f, .05f, 2.2f}, green, .006f);
        for (float s : {-.5f, .5f}) d.box({s, -.01f, 1.16f}, {.09f, .12f, 2.32f}, post, .005f);
        d.box({0, -.01f, 2.3f}, {1.1f, .12f, .1f}, post, .005f);
        d.box({.36f, -.03f, 1.1f}, {.03f, .06f, .14f}, steel);
        d.box({0, -.4f, .2f}, {1.2f, .8f, .5f}, concrete, .015f);
        d.box({0, -1.f, .02f}, {1.2f, .4f, .36f}, concrete, .015f);
        auto w = group("Mill window", wall, at(2.05f, hy + .045f, 1.95f) * turn(kPi));
        w.box({}, {1.1f, .02f, .95f}, dark);
        for (float s : {-1.f, 0.f, 1.f}) {
            w.box({s * .55f, -.03f, 0}, {.06f, .06f, 1.f}, white, .005f);
            w.box({0, -.03f, s * .475f}, {1.12f, .05f, s == 0 ? .035f : .06f}, white, .005f);
        }
        group("Window panes", glass, w.frame).box({0, -.02f, 0}, {1.06f, .005f, .92f}, pane);
        auto box = group("Isolator and conduit", doors, at(-6.2f, hy + .05f, 0) * turn(kPi));
        box.box({0, -.1f, 1.6f}, {.42f, .2f, .6f}, steel, .012f);
        box.box({.13f, -.215f, 1.6f}, {.04f, .05f, .14f}, red);
        for (float s : {-.1f, .08f}) box.pipe({s, -.06f, 1.9f}, {s, -.06f, kEave - .1f}, .02f, zinc);
        for (float x : {-8.35f, -4.05f, 1.2f}) {
            auto l = group("Barn lamp", doors, at(x, hy + .05f, 4.45f));
            l.elbowed({{0, 0, 0}, {0, .35f, .12f}, {0, .5f, -.02f}}, .015f, .12f, steel, 8);
            l.in(at(0, .5f, -.14f)).drum(.2f, .06f, 0, .13f, green, 24);
        }
    }

    void doorway(float x, float w, int id) {
        // Insulated kiln door hangs from a trolley rail; the second stands partly drawn.
        auto a = group("Kiln door", doors, at(x, hy + .02f, 0) * turn(kPi));
        float h = 3.95f, slide = id ? 2.15f : 0;
        auto leaf = a.in(at(-slide, -.13f, 0));
        auto skin = group("Door boards", doors, leaf.frame);
        for (int i = 0; i < 12; i++) {
            Rng r(seed.child("door_board", 20 * id + i));
            float tone = r.range(.75f, 1.2f);
            coat(skin, {(i - 5.5f) * w / 11.95f, .004f * (i % 2), h / 2 + .1f}, {w / 12.05f, .08f, h}, .09f, red, [this, tone](Vec3 p, Vec3 n) {
                // Oxide paint chalks high up and wears back to grey board at the kick zone.
                float bare = fbm({p.x * 21, p.y, p.z * 1.6f}, 4) + .34f * smoothstep(1.3f, .1f, p.z);
                Vec4 c = gain(grey({.1f, .019f, .013f}, .22f), tone * (1 + .4f * fbm(p * 1.7f, 3)));
                c = mix(c, gain(grey({.19f, .155f, .115f}, .29f), tone), smoothstep(.42f - .22f * wear, .62f - .22f * wear, bare));
                return mix(c, grey({.075f, .056f, .04f}, .11f), .7f * wear * smoothstep(.55f, .1f, p.z));
            });
        }
        for (float z : {.45f, 2.05f, 3.7f}) leaf.box({0, -.06f, z}, {w + .02f, .035f, .13f}, steel);
        for (float s : {-1.f, 1.f}) leaf.bar({s * w * .47f, -.065f, .5f}, {-s * w * .47f, -.065f, 2.f}, .02f, .09f, steel);
        for (float s : {-1.f, 1.f}) {
            leaf.box({s * w * .38f, -.01f, h + .2f}, {.09f, .03f, .42f}, steel);
            leaf.pipe({s * w * .38f, -.03f, h + .36f}, {s * w * .38f, .03f, h + .36f}, .07f, steel, 18);
        }
        a.box({-.9f, -.13f, h + .29f}, {w + 2.4f, .05f, .06f}, steel);
        for (float u = -2.5f; u < 1.8f; u += .85f) a.box({u, -.07f, h + .33f}, {.06f, .12f, .12f}, steel);
        a.box({-.9f, -.2f, h + .46f}, {w + 2.5f, .3f, .012f}, zinc);
        for (float s : {-1.f, 1.f}) a.box({s * (w / 2 + .06f), 0, h / 2}, {.16f, .2f, h}, post, .008f);
        // Kiln cart rails carry the charge out onto the apron.
        auto r = group("Kiln rails", deck, at(x, 0, 0));
        for (float s : {-.72f, .72f}) {
            r.box({s, hy + .2f, .045f}, {.05f, 4.6f, .09f}, steel);
            r.box({s, hy + .2f, .092f}, {.032f, 4.6f, .012f}, bright);
        }
        for (float y = hy - 1.8f; y < hy + 2.5f; y += .62f) r.box({0, y, -.02f}, {2.1f, .2f, .12f}, post, .01f);
        if (!id) return;
        for (float y : {hy - 1.3f, hy - .15f}) {
            r.box({0, y, .28f}, {2.6f, .12f, .16f}, steel);
            for (float s : {-.72f, .72f}) r.pipe({s - .04f, y, .19f}, {s + .04f, y, .19f}, .1f, steel, 20);
        }
        pack({x + .05f, hy - .75f, .36f}, 0, 18, .15f, seed.child("charge"), .56f);
        pack({x - .02f, hy - .75f, 1.5f}, 0, 18, .15f, seed.child("charge", 1), .56f);
    }

    void kilnVents() {
        auto a = group("Vent curbs and flaps", vents);
        float slope = std::atan(kPitch);
        for (int s : {-1, 1})
            for (int i = 0; i < 6; i++) {
                float x = -6.4f + i * 1.72f, y = 1.05f;
                Rng r(seed.child("flap", 10 * i + s));
                float lift = r.range(.15f, 1.f);
                auto v = a.in(at(x, s * y, ridge - y * kPitch + .25f) * turn(s > 0 ? kPi : 0) * Mat4::rotation_x(slope));
                for (float k : {-1.f, 1.f}) {
                    v.box({k * .33f, 0, .13f}, {.03f, .66f, .3f}, zinc);
                    v.box({0, k * .33f, .13f}, {.68f, .03f, .3f}, zinc);
                }
                v.box({0, 0, .2f}, {.63f, .63f, .02f}, dark);
                v.box({0, 0, -.005f}, {.95f, 1.f, .012f}, zinc);
                v.in(at(0, .35f, .29f) * Mat4::rotation_x(-lift)).box({0, -.37f, .012f}, {.76f, .78f, .022f}, bright, .005f);
                v.bar({.3f, -.2f, .24f}, {.3f, -.3f * std::cos(lift), .3f + .6f * std::sin(lift)}, .015f, .015f, steel);
            }
        // Actuator shaft links each bank of flaps.
        for (float s : {-1.f, 1.f}) a.pipe({-6.9f, s * 1.44f, ridge - 1.44f * kPitch + .42f}, {2.7f, s * 1.44f, ridge - 1.44f * kPitch + .42f}, .016f, steel);
    }

    // Lock-seam duct: a shallow helical rib every 14 cm along the pipe.
    void spiral(const Brush& b, Vec3 from, Vec3 to, float r) {
        auto f = Basis::from_normal(to - from);
        float len = length(to - from);
        Mesh m;
        m.default_material = bright;
        m.default_part = dust;
        constexpr int sides = 36;
        int rows = std::max(2, int(len / .024f));
        for (int j = 0; j <= rows; j++)
            for (int i = 0; i <= sides; i++) {
                float z = len * j / rows, u = float(i) / sides, turnout = z / .145f - u;
                float d = std::abs(turnout - std::round(turnout));
                m.positions.push_back(polar(i == sides ? 0 : u * kTwoPi, r + .007f * smoothstep(.17f, .05f, d), z));
                m.uvs.push_back({u, z});
                uint32_t k = j * (sides + 1) + i, l = k + sides + 1;
                if (i < sides && j < rows) m.indices.insert(m.indices.end(), {k, k + 1, l + 1, k, l + 1, l});
            }
        geom_ops::compute_normals(m);
        b.add(m, Mat4::from_basis(f.tangent, f.bitangent, f.normal, from));
    }

    void extraction() {
        Vec3 c = cyclone;
        float skin = ridge - c.y * kPitch + .24f, foot = skin + .85f, neck = foot + 1.75f, top = neck + 1.35f, r = .88f;
        auto a = group("Cyclone body", dust, at(c.x, c.y, 0));
        std::vector<Vec2> body;
        for (int i = 0; i <= 14; i++) body.push_back({lerpf(.13f, r, i / 14.f), lerpf(foot, neck, i / 14.f)});
        a.add(lathe(body, 72, bright, dust));
        a.add(barrel(r, neck, top, 72, 6, bright, dust));
        a.add(lathe({{r, top}, {.34f, top + .16f}}, 72, bright, dust));
        for (float z : {neck, neck + .66f, top}) a.add(lathe({{r, z - .03f}, {r + .035f, z - .028f}, {r + .035f, z + .028f}, {r, z + .03f}}, 72, zinc, dust));
        for (int i = 1; i < 4; i++) {
            float t = i / 4.f, q = lerpf(.13f, r, t), z = lerpf(foot, neck, t);
            a.add(lathe({{q, z - .02f}, {q + .025f, z}, {q + .006f, z + .02f}}, 60, zinc, dust));
        }
        a.add(barrel(.34f, top + .1f, top + .7f, 40, 2, bright, dust));
        a.drum(.62f, .1f, top + .98f, top + 1.24f, zinc, 40);
        a.drum(.62f, .62f, top + .95f, top + .98f, zinc, 40);
        a.drum(.31f, .31f, top + .69f, top + .7f, dark, 30);
        for (int i = 0; i < 4; i++) {
            Vec3 d = polar(i * kHalfPi + .5f, .35f);
            a.pipe(d + Z * (top + .5f), d * 1.5f + Z * (top + .97f), .012f, steel);
        }
        // Angle-iron cradle spreads the load over two rafters.
        for (float u : {-1.f, 1.f})
            for (float v : {-1.f, 1.f}) {
                float down = ridge - (c.y + v * .85f) * kPitch + .22f;
                a.bar({u * .85f, v * .85f, down}, {u * .72f, v * .72f, neck + .3f}, .075f, .075f, steel);
                a.box({u * .85f, v * .85f, down + .02f}, {.26f, .26f, .05f}, steel);
            }
        for (float v : {-1.f, 1.f}) {
            a.bar({-.8f, v * .8f, foot + .2f}, {.8f, v * .8f, foot + .2f}, .06f, .06f, steel);
            a.bar({v * .8f, -.8f, foot + .2f}, {v * .8f, .8f, foot + .2f}, .06f, .06f, steel);
            a.bar({-.84f, v * .84f, foot - .5f}, {.76f, v * .76f, neck + .1f}, .045f, .045f, steel);
            a.bar({v * .84f, .84f, foot - .5f}, {v * .76f, -.76f, neck + .1f}, .045f, .045f, steel);
        }
        // Involute inlet box and the duct run from the head rig.
        float inlet = top - .36f, edge = r - .2f;
        a.box({.45f, edge, inlet}, {1.f, .42f, .6f}, bright, .01f);
        auto d = group("Spiral duct", dust);
        Vec3 port{c.x + .95f, c.y + edge, inlet}, rise{2.35f, c.y + edge, 0};
        float low = ridge - rise.y * kPitch + .2f, height = low + 1.25f;
        d.elbowed({port, port + X * .5f, port + Vec3{1.1f, 0, -.2f}}, .215f, .3f, bright, 30);
        Vec3 start = port + Vec3{1.05f, 0, -.18f}, finish{rise.x - .62f, rise.y, height};
        spiral(d, start, finish, .21f);
        d.elbowed({finish, finish + X * .62f, {rise.x, rise.y, height - .7f}}, .216f, .5f, bright, 30);
        spiral(d, {rise.x, rise.y, height - .62f}, {rise.x, rise.y, low - .3f}, .21f);
        d.in(at(rise.x, rise.y, 0)).drum(.42f, .23f, low - .16f, low + .2f, zinc, 36);
        int joints = 4;
        for (int i = 0; i <= joints; i++) {
            Vec3 p = lerp(start, finish, (i + .1f) / (joints + .2f)), u = normalize(finish - start);
            d.pipe(p - u * .035f, p + u * .035f, .232f, zinc, 32);
            if (!i) continue;
            float ground = ridge - p.y * kPitch + .24f;
            for (float s : {-.3f, .3f}) d.bar({p.x, p.y + s, ground - s * kPitch}, {p.x, p.y + s * .72f, p.z}, .04f, .04f, steel);
            d.bar({p.x, p.y - .24f, p.z - .22f}, {p.x, p.y + .24f, p.z - .22f}, .04f, .04f, steel);
        }
        // Rotary valve and drop leg into the bin.
        a.pipe({-.16f, 0, foot - .14f}, {.16f, 0, foot - .14f}, .17f, green, 24);
        a.pipe({.16f, 0, foot - .14f}, {.45f, 0, foot - .14f}, .09f, green, 18);
        a.drum(.14f, .14f, foot - .02f, foot + .03f, zinc);
        float mouth = 5.95f;
        d.elbowed({{c.x, c.y, foot - .28f}, {c.x, c.y, foot - .55f}, {bin.x + .45f, bin.y, mouth + .55f}, {bin.x, bin.y, mouth + .45f}, {bin.x, bin.y, mouth - .15f}}, .15f, .4f, bright, 26);
    }

    void hopperBin() {
        auto a = group("Bin frame", hopper, at(bin.x, bin.y, 0));
        auto p = group("Bin plate", hopper, at(bin.x, bin.y, 0));
        auto f = group("Bin footings", sill, at(bin.x, bin.y, 0));
        float h = 1.3f, low = 3.55f, high = 5.75f, throat = 2.65f;
        Vec4 paint = grey({.05f, .15f, .085f}, .27f);
        Tint t = [&](Vec3 q, Vec3 n) {
            Vec4 c = chipped(q, paint, .5f + .5f * wear, .06f);
            return mix(c, grey({.4f, .29f, .165f}, .44f), .55f * wear * smoothstep(.1f, .8f, n.z));
        };
        for (float s : {-1.f, 1.f}) {
            coat(p, {s * h, 0, (low + high) / 2}, {.012f, 2 * h, high - low}, .09f, green, t);
            coat(p, {0, s * h, (low + high) / 2}, {2 * h, .012f, high - low}, .09f, green, t);
            for (float k : {-.65f, 0.f, .65f}) {
                a.box({s * (h + .035f), k, (low + high) / 2}, {.06f, .06f, high - low}, green);
                a.box({k, s * (h + .035f), (low + high) / 2}, {.06f, .06f, high - low}, green);
            }
            for (float z : {low, high}) {
                a.box({s * (h + .03f), 0, z}, {.09f, 2 * h + .15f, .09f}, green);
                a.box({0, s * (h + .03f), z}, {2 * h + .15f, .09f, .09f}, green);
            }
        }
        Mesh cone;
        cone.default_material = green;
        cone.default_part = hopper;
        cone.double_sided = true;
        std::array<Vec2, 4> corner{{{-1, -1}, {1, -1}, {1, 1}, {-1, 1}}};
        for (int side = 0; side < 4; side++)
            for (int j = 0; j <= 10; j++)
                for (int i = 0; i <= 20; i++) {
                    float r = lerpf(.24f, h, j / 10.f);
                    Vec2 e = corner[side] + (corner[(side + 1) % 4] - corner[side]) * (i / 20.f);
                    cone.positions.push_back({e.x * r, e.y * r, lerpf(throat, low, j / 10.f)});
                    uint32_t k = side * 231 + j * 21 + i;
                    if (i < 20 && j < 10) cone.indices.insert(cone.indices.end(), {k, k + 1, k + 22, k, k + 22, k + 21});
                }
        geom_ops::compute_normals(cone);
        geom_ops::append_mesh(*p.mesh, stain(cone, p.frame, t), p.frame);
        a.box({0, 0, throat - .04f}, {.62f, .56f, .09f}, steel);
        a.box({.42f, 0, throat - .04f}, {.4f, .1f, .06f}, steel);
        for (float u : {-h, h})
            for (float v : {-h, h}) {
                a.box({u, v, low / 2 + .1f}, {.14f, .14f, low + .1f}, green, .006f);
                f.box({u, v, -.08f}, {.6f, .6f, .56f}, concrete, .025f);
                a.box({u, v, .215f}, {.3f, .3f, .03f}, steel);
                for (float k : {-.1f, .1f}) bolts->add(a.frame * at(u + k, v - k, .23f) * Mat4::scale(1.4f));
            }
        for (float s : {-h, h}) {
            a.bar({s, -h, .5f}, {s, h, low - .15f}, .06f, .06f, green);
            a.bar({s, h, .5f}, {s, -h, low - .15f}, .06f, .06f, green);
        }
        a.bar({-h, -h, 1.4f}, {-h, h, 1.4f}, .07f, .07f, green);
        // Expanded-metal lid leaves the charge visible around the drop leg.
        for (int i = -6; i <= 6; i++) {
            a.box({i * .19f, 0, high + .02f}, {.02f, 2 * h, .03f}, zinc);
            a.box({0, i * .19f, high + .02f}, {2 * h, .02f, .03f}, zinc);
        }
        a.in(turn(-kHalfPi) * at(.5f, -h - .03f, 0)).ladder(.05f, high + .05f, yellow);
        surface("Bin charge", waste, loose, {bin.x - h + .02f, bin.y - h + .02f}, {bin.x + h - .02f, bin.y + h - .02f}, .06f, [&](Vec2 q, Vec4& c, float&) {
            float d = length(q - Vec2{bin.x, bin.y});
            c = gain(grey({.46f, .33f, .185f}, .5f), 1 + .35f * fbm({q.x * 6, q.y * 6, 1}, 3));
            return high - .12f - .33f * d + .04f * fbm({q.x * 4, q.y * 4, 2}, 3);
        });
        heap({bin.x + .1f, bin.y - .1f}, 1.75f, .95f, 3);
    }
    void heap(Vec2 c, float radius, float height, float key) {
        surface("Sawdust heap", waste, loose, c - Vec2(radius * 1.25f), c + Vec2(radius * 1.25f), .055f, [&](Vec2 q, Vec4& col, float& wet) {
            Vec3 p{q.x, q.y, key};
            float d = length(q - c) / radius + .22f * fbm(p * 1.4f, 3);
            float h = height * std::max(0.f, 1 - d) * (1 + .25f * smoothstep(0, .5f, d)) + .03f * fbm(p * 6, 3);
            col = gain(grey({.44f, .31f, .17f}, .48f), 1 + .3f * fbm(p * 7, 3) + .25f * fbm(p * 1.2f, 2));
            col = mix(col, grey({.24f, .155f, .085f}, .3f), smoothstep(.55f, 1.f, d));
            wet = .3f * env.moisture * smoothstep(.6f, 1, d);
            return h - .1f * smoothstep(.86f, 1.15f, d);
        });
    }

    std::array<InstanceGroup*, 3> timberLogs{};
    std::array<InstanceGroup*, 6> boards{};
    InstanceGroup* stickers = nullptr;
    InstanceGroup* bearers = nullptr;

    void catalogue() {
        for (int k = 0; k < 3; k++) {
            // 5.4 m stems along X with taper, sweep and flared butts. Radius is per unit instance scale.
            Rng r(seed.child("log", k));
            float bow = r.range(-.05f, .05f), ph = r.uniform() * 9;
            constexpr int sides = 56, rows = 60;
            Mesh m;
            m.default_material = bark;
            m.default_part = logs;
            for (int j = 0; j <= rows; j++)
                for (int i = 0; i <= sides; i++) {
                    float v = float(j) / rows, u = float(i) / sides;
                    Vec3 d = polar(i == sides ? 0 : u * kTwoPi);
                    float rad = .25f * (1.06f - .15f * v + .07f * std::exp(-9 * v));
                    float x = (v - .5f) * 5.4f, warp = fbm({d.x * 2, d.y * 2, x + ph}, 3);
                    Vec2 cell = worley_noise({d.x * 3.4f + .5f * warp, d.y * 3.4f, x * 2.1f + ph});
                    float crack = 1 - smoothstep(.02f, .2f, cell.y - cell.x);
                    rad += .016f * fbm({d.x * 1.8f, d.y * 1.8f, v * 5 + ph}, 3) - .011f * crack;
                    for (int b = 0; b < 3; b++) {
                        float a0 = b * 2.3f + ph, v0 = .2f + .27f * b;
                        rad += .035f * std::exp(-(std::pow((v - v0) * 40, 2.f) + 26 * (1 - dot(d, polar(a0)))));
                    }
                    m.positions.push_back({(v - .5f) * 5.4f, d.x * rad, d.y * rad + bow * std::sin(kPi * v)});
                    m.uvs.push_back({u, v});
                    m.vertex_albedo.push_back(barkTone(d, x, crack, ph));
                    uint32_t q = j * (sides + 1) + i, w = q + sides + 1;
                    if (i < sides && j < rows) m.indices.insert(m.indices.end(), {q, q + 1, w + 1, q, w + 1, w});
                }
            geom_ops::compute_normals(m);
            Mesh cut;
            cut.default_material = butt;
            cut.default_part = logs;
            constexpr int rings = 14;
            for (int e : {0, 1}) {
                uint32_t base = cut.positions.size();
                Vec3 c{(e - .5f) * 5.4f, 0, 0};
                for (int j = 0; j <= rings; j++)
                    for (int i = 0; i <= sides; i++) {
                        float t = float(j) / rings;
                        Vec3 d = polar(i * kTwoPi / sides, t);
                        cut.positions.push_back(lerp(c, m.positions[size_t(e) * rows * (sides + 1) + i], t));
                        cut.vertex_albedo.push_back(buttTone({d.x, d.y}, ph + 3 * e));
                        uint32_t q = base + j * (sides + 1) + i, w = q + sides + 1;
                        if (i == sides || j == rings) continue;
                        if (e) cut.indices.insert(cut.indices.end(), {q, w, w + 1, q, w + 1, q + 1});
                        else cut.indices.insert(cut.indices.end(), {q, w + 1, w, q, q + 1, w + 1});
                    }
            }
            geom_ops::compute_normals(cut);
            Prototype p;
            p.name = "Sawlog";
            p.meshes = {std::move(m), std::move(cut)};
            timberLogs[k] = &repeated(std::move(p));
        }
        for (int k = 0; k < 6; k++) {
            Rng r(seed.child("board", k));
            float cup = r.range(-.003f, .003f), warp = r.range(-.008f, .008f);
            Mesh m = plate_box({4.9f, .14f, .038f}, {96, 8, 2}, sawn, lumber);
            m.face_materials.assign(m.triangle_count(), sawn);
            for (size_t i = 0; i < m.positions.size(); i++) {
                Vec3& p = m.positions[i];
                m.vertex_albedo.push_back(std::abs(m.normals[i].x) > .5f ? gain(grey({.4f, .27f, .14f}, .47f), 1 + .5f * gradient_noise(p * 90)) : grain(p, k));
                p.z += cup * (1 - std::pow(p.y / .07f, 2.f)) + warp * std::sin(p.x * .64f + k) * p.y * 7;
            }
            for (size_t f = 0; f < m.triangle_count(); f++)
                if (std::abs(m.normals[m.indices[3 * f]].x) > .5f) m.face_materials[f] = endgrain;
            geom_ops::compute_tangents(m);
            Prototype p;
            p.name = "Sawn plank";
            p.meshes.push_back(std::move(m));
            boards[k] = &repeated(std::move(p));
        }
        Prototype s;
        s.name = "Drying sticker";
        s.meshes.push_back(geom_ops::make_box({.016f, .59f, .0095f}, board, lumber));
        stickers = &repeated(std::move(s));
        Prototype b;
        b.name = "Bunk";
        b.meshes.push_back(geom_ops::make_beveled_box({.05f, .62f, .05f}, .006f, post, lumber));
        bearers = &repeated(std::move(b));
    }

    // One drying pack: boards in open courses over stickers aligned with the bunks.
    void pack(Vec3 at0, float yaw, int courses, float aged, Seed key, float length = 1) {
        Rng r(key);
        Mat4 home = Mat4::translation(at0) * turn(yaw);
        Vec3 fresh{1.02f, 1, .96f}, grey0{.56f, .66f, .92f};
        Vec3 tone = lerp(fresh, grey0, aged) * r.range(.85f, 1.05f);
        for (int i = 0; i < 5; i++) bearers->add(home * at((i - 2) * 1.12f * length, 0, .05f), toned(r.range(.7f, 1.2f)));
        for (int j = 0; j < courses; j++) {
            float z = .1f + .019f + j * .0575f;
            for (int i = 0; i < 8; i++) {
                float dx = r.normal(0, .02f), dy = r.normal(0, .003f), shade = r.range(.72f, 1.22f);
                int kind = r.range_int(0, 5);
                bool flip = r.chance(.5f);
                if (j == courses - 1 && i > 5 && r.chance(.5f)) continue;
                InstanceState s = toned(shade);
                s.tint_scale = tone * shade;
                s.weathering = .4f * aged;
                boards[kind]->add(home * at(dx, (i - 3.5f) * .1475f + dy, z) * turn(flip ? kPi : 0) * Mat4::scale({length, 1, 1}), s);
            }
            for (int i = 0; i < 5; i++) {
                float dx = r.normal(0, .012f), dy = r.normal(0, .014f);
                stickers->add(home * at((i - 2) * 1.12f * length + dx, dy, z + .0285f), toned(r.range(.8f, 1.4f)));
            }
        }
    }

    void lumberYard() {
        struct Slot {
            float x, y, yaw;
            int high, courses;
            float aged;
        };
        const std::array<Slot, 9> slots{{{-8.3f, 9.35f, .015f, 1, 17, .1f}, {-2.75f, 9.3f, -.01f, 1, 16, .75f}, {-8.35f, 11.15f, -.012f, 2, 16, .85f}, {-2.8f, 11.2f, .02f, 1, 17, .25f}, {3.0f, 11.1f, .01f, 1, 17, .5f}, {-8.f, -8.1f, .01f, 2, 16, .9f}, {-2.3f, -8.2f, -.02f, 1, 16, .6f}, {3.4f, -8.f, .012f, 1, 14, .3f}, {9.2f, 11.f, -.05f, 1, 9, 0.f}}};
        auto lid = group("Pack cover weights", lumber);
        int used = 0;
        for (size_t i = 0; i < slots.size(); i++) {
            auto s = slots[i];
            float tall = .1f + s.courses * .0575f + .02f;
            for (int h = 0; h < s.high && used < packs; h++, used++)
                pack({s.x + .04f * h, s.y - .02f * h, h * tall - .01f}, s.yaw + .012f * h, s.courses, s.aged, seed.child("pack", 10 * i + h));
            if (i != 1 && i != 2 && i != 5) continue;
            // Roofing offcuts weighted with block keep rain off the seasoned packs.
            float z = s.high * tall + .03f;
            for (float u : {-1.7f, 0.f, 1.7f})
                cladding("Pack cover", lumber, at(s.x + u, s.y, z + .012f * (u == 0)) * turn(s.yaw) * Mat4::rotation_x(.02f) * at(0, -.72f, 0), 1.8f, 1.44f, .9f, seed.child("lid", 10 * i + int(u + 2)));
            Rng r(seed.child("weight", i));
            for (int k = 0; k < 5; k++) {
                float u = -2.2f + 1.1f * k, v = r.range(-.4f, .4f), yaw = r.range(-.7f, .7f);
                lid.in(at(s.x + u, s.y + v, z + .1f) * turn(yaw)).box({}, {.39f, .19f, .19f}, concrete, .008f);
            }
        }
    }

    void logDeck() {
        auto a = group("Skid rails", deck);
        float end = hx + 2.55f, start = 5.1f, z = .92f;
        for (float y : {-2.2f, -.75f, .75f, 2.2f}) {
            a.wide({start - .6f, y, z - .15f}, {end, y, z - .15f}, .3f, .17f, .012f, .02f, steel);
            a.box({(start - .6f + end) / 2, y, z + .015f}, {end - start + .6f, .05f, .03f}, bright);
            for (float x = start; x < end + .1f; x += 2.05f) {
                a.box({x, y, z / 2 - .22f}, {.16f, .16f, z - .1f}, post, .01f);
                a.box({x, y, -.05f}, {.42f, .42f, .3f}, concrete, .02f);
            }
            a.box({end - .06f, y, z + .22f}, {.12f, .12f, .5f}, steel);
            // Haul chain with raised dogs.
            for (float x = start - .5f; x < end - .3f; x += .17f) a.box({x, y + .09f, z + .02f}, {.12f, .045f, .03f}, steel);
        }
        for (float x = start; x < end; x += 4.1f) a.bar({x, -2.2f, .3f}, {x, 2.2f, .3f}, .1f, .16f, post);
        // Logs settle into the troughs of the course below.
        Rng r(seed.child("roll"));
        std::vector<Vec3> bed;
        float x = end - .42f;
        while (x > start + .5f) {
            float rad = r.range(.17f, .3f);
            x -= rad;
            bed.push_back({x, rad, z + .03f + rad});
            x -= rad + r.range(.005f, .05f);
            if (r.chance(.07f)) x -= .4f;
        }
        auto roll = [&](float px, float pz, float rad) {
            int k = r.range_int(0, 2);
            float len = r.range(.88f, 1.07f), spin = r.uniform() * kTwoPi, dy = r.range(-.28f, .28f), yaw = r.range(-.02f, .02f), tone = r.range(.75f, 1.25f);
            bool flip = r.chance(.5f);
            timberLogs[k]->add(at(px, dy, pz) * turn(kHalfPi + yaw + (flip ? kPi : 0.f)) * Mat4::rotation_x(spin) * Mat4::scale({len, rad / .25f, rad / .25f}), toned(tone));
        };
        for (auto b : bed) roll(b.x, b.z, b.y);
        for (size_t i = 0; i + 1 < bed.size() - 3; i++) {
            Vec3 p = bed[i], q = bed[i + 1];
            float gap = p.x - q.x, rad = r.range(.17f, .27f);
            if (gap > p.y + q.y + .1f || i % 5 == 4) continue;
            float A = p.y + rad, C = q.y + rad, along = (gap * gap + A * A - C * C) / (2 * gap);
            float up = std::sqrt(std::max(.01f, A * A - along * along));
            if (i % 2 == 0) roll(p.x - along, p.z + up + (q.z - p.z) * along / gap, rad);
        }
        // Band head rig: wheel guards, blade guide, carriage track and operator's console.
        auto m = group("Head rig", deck, at(4.05f, .6f, 0));
        for (float s : {.72f, 2.45f}) {
            m.pipe({-.17f, 0, s}, {.17f, 0, s}, .58f, green, 48);
            m.pipe({.17f, 0, s}, {.2f, 0, s}, .5f, yellow, 48);
            m.pipe({.2f, 0, s}, {.3f, 0, s}, .1f, steel, 20);
        }
        m.box({0, .42f, 1.58f}, {.3f, .28f, 1.75f}, green, .02f);
        m.box({0, .95f, .85f}, {.6f, .7f, 1.5f}, green, .03f);
        m.pipe({0, 1.3f, .55f}, {0, 2.f, .55f}, .24f, steel, 28);
        for (float u : {-.62f, -.22f}) m.box({u, 0, .3f}, {.06f, 9.6f, .1f}, steel);
        for (float y = -4.6f; y < 4.7f; y += 1.1f) m.box({-.42f, y, .11f}, {.7f, .14f, .3f}, post);
        m.box({-.42f, -2.6f, .5f}, {.62f, 3.2f, .16f}, yellow, .01f);
        for (float y : {-3.8f, -2.6f, -1.4f}) m.box({-.66f, y, .95f}, {.1f, .14f, .8f}, yellow, .01f);
        m.box({-.3f, 3.6f, .6f}, {.7f, .5f, 1.2f}, steel, .02f);
        auto h = group("Dust pickup", dust);
        spiral(h, {2.35f, cyclone.y + .68f, kEave + 1.2f}, {2.35f, cyclone.y + .68f, 3.3f}, .205f);
    }

    void ground() {
        Vec2 lo{-hx - 4.8f, -hy - 4.f}, hi{hx + 4.2f, hy + 7.3f};
        surface("Mill yard", yard, stony, lo, hi, .16f, [&](Vec2 p, Vec4& c, float& wet) {
            Vec3 q{p.x, p.y, 0};
            float broad = fbm(q * .38f, 4), fine = fbm(q * 3.4f, 3);
            c = gain(grey({.195f, .172f, .142f}, .235f), 1 + .5f * broad + .4f * fine);
            // Forklift ruts sweep from the kiln doors past the drying rows.
            float path = 9;
            for (float s : {-.62f, .62f}) {
                path = std::min(path, std::abs(p.y - (hy + 1.75f + s) - .5f * std::sin(p.x * .32f)));
                float bend = p.x - 6.1f - s - .06f * (p.y - 8) * (p.y - 8);
                if (p.y > hy + 1) path = std::min(path, std::abs(bend));
            }
            float rut = smoothstep(.36f, .1f, path + .18f * fine) * smoothstep(-.4f, .15f, broad + .2f);
            c = mix(c, grey({.095f, .073f, .05f}, .135f), .75f * rut);
            // Fibre drifts out of the open bay and settles beneath the bin.
            float spill = smoothstep(3.6f, -.5f, std::max({kWing - p.x, p.x - hx - 1.2f, std::abs(p.y) - hy + .6f}) + 2.2f * broad + fine);
            spill = std::max(spill, smoothstep(3.6f, .8f, length(p - Vec2{bin.x, bin.y}) + 1.8f * broad));
            c = mix(c, gain(grey({.36f, .25f, .14f}, .41f), 1 + .35f * fine), .85f * spill);
            float drip = std::abs(std::abs(p.y) - hy - kOver);
            c = gain(c, 1 - .35f * smoothstep(.22f, .04f, drip + .1f * fine) * (std::abs(p.x) < hx));
            float d = verge(p, lo, hi, 2.2f);
            c = margin(c, p, d);
            wet = saturate(env.moisture * (1.1f * rut + .5f * smoothstep(.2f, 0, drip)));
            return feather(d) + .02f * fine - .045f * rut + .015f * spill;
        });
        aggregate(yard);
        sprouts(grass);
        for (int i = 0; i < 9000; i++) {
            Rng r(seed.child("chip", i));
            float u = r.range(lo.x, hi.x), v = r.range(lo.y, hi.y), size = .009f + .036f * std::pow(r.uniform(), 3.f);
            if ((u < kWing && std::abs(v) < hy + .02f && u > -hx) || verge({u, v}, lo, hi, 2.2f) < .1f) continue;
            stone(r, {u, v, .012f}, size, 1.05f);
        }
        for (int i = 0; i < 700; i++) {
            Rng r(seed.child("weed_site", i));
            float t = r.uniform(), size = r.range(.4f, 1.2f), off = r.range(.05f, .3f);
            Vec3 p;
            if (i % 3 == 0) p = {lerpf(-hx, kWing, t), -hy - off, 0};
            else if (i % 3 == 1) p = {lerpf(lo.x + .9f, hi.x - .9f, t), r.chance(.5f) ? lo.y + 1.2f - 3 * off : hi.y - 1.2f + 3 * off, 0};
            else p = {r.chance(.5f) ? lo.x + 1.2f - 3 * off : hi.x - 1.2f + 3 * off, lerpf(lo.y + 1, hi.y - 1, t), 0};
            if (r.chance(.5f + 1.3f * gradient_noise(p * .6f))) weed(r, p, size);
        }
        // Slabwood and offcuts from the edger, thrown clear of the bay.
        for (int i = 0; i < 46; i++) {
            Rng r(seed.child("offcut", i));
            float ang = r.normal(.35f, .35f), len = r.range(.22f, .6f), tilt = r.normal(0, .06f);
            float u = 7.6f + r.normal(0, .8f), v = -hy - 1.35f + r.normal(0, .38f), z = .03f + .42f * r.uniform() * std::exp(-.8f * std::abs(u - 7.6f));
            InstanceState s = toned(r.range(.6f, 1.15f));
            boards[r.range_int(0, 5)]->add(at(u, v, z) * turn(ang) * Mat4::rotation_y(tilt) * Mat4::scale({len, r.range(.8f, 1.6f), 1.1f}), s);
        }
        heap({9.3f, -hy + .9f}, 1.3f, .55f, 8);
        grade(lo - Vec2(.4f), hi + Vec2(.4f), -.04f, 10, 3.6f);
    }

    void build() {
        Prototype p;
        p.name = "Carriage bolt";
        Brush b{&p.meshes.emplace_back(), timber};
        b.drum(.024f, .024f, 0, .005f, steel, 10);
        b.drum(.017f, .015f, .005f, .022f, steel, 6);
        bolts = &repeated(std::move(p));
        Prototype q;
        q.name = "Roofing screw";
        Brush c{&q.meshes.emplace_back(), roof};
        c.drum(.012f, .009f, 0, .007f, steel, 6);
        screws = &repeated(std::move(q));
        catalogue();
        timbers();
        envelope();
        kilnVents();
        extraction();
        hopperBin();
        logDeck();
        lumberYard();
        ground();
        deliver(146000);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "sawmill_timber_kiln_shed";
    out.category = "structure.industrial";
    Sawmill(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("sawmill_timber_kiln_shed", "structure.industrial",
                    "Timber-frame sawmill and kiln shed with log deck, rooftop cyclone, hopper bin and stickered lumber",
                    generate)
