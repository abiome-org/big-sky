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
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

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
    // Pair of bolted faces around a pipe joint.
    void flange(Vec3 p, Vec3 axis, float r, MaterialId mat, MaterialId bolt) const {
        axis = normalize(axis);
        auto f = Basis::from_normal(axis);
        float t = .16f * r + .008f, rim = 1.72f * r;
        pipe(p - axis * (t + .003f), p - axis * .003f, rim, mat, 18);
        pipe(p + axis * .003f, p + axis * (t + .003f), rim, mat, 18);
        for (int i = 0; i < 8; i++) {
            Vec3 d = f.to_world(polar((i + .5f) * kTwoPi / 8, 1.38f * r));
            pipe(p + d - axis * (t + .022f), p + d + axis * (t + .022f), .1f * r + .003f, bolt, 6);
        }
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
    // Stencil strokes in the local XZ plane, facing -Y. A radius wraps them around a drum.
    void letter(std::string_view text, float height, MaterialId mat, float radius = 0, float weight = .16f) const {
        constexpr std::string_view glyphs[] = {
            "0:0040460600",    "1:152620 1030",  "2:064643030040", "3:06464000 1343", "4:060343 4640",
            "5:460603434000",  "6:460600404303", "7:064610",       "8:0040460600 0343", "9:430306464000",
            "A:00051646544540 0343", "B:000636454303 033342413000", "C:46060040", "D:00063645413000", "E:46060040 0333", "F:460600 0333",
            "H:0006 4640 0343", "I:2620", "K:0006 460340", "L:060040", "M:0006234640", "N:00064046", "O:0040460600",
            "P:0006464303", "R:0006464303 1340", "S:460603434000", "T:0646 2620", "U:06004046", "W:0600244046", "-:0343"};
        float cell = height / 6, w = weight * height * .5f, pitch = 5.6f * cell;
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        m.double_sided = true;
        auto put = [&](Vec2 p) {
            m.positions.push_back(radius > 0 ? Vec3{radius * std::sin(p.x / radius),
                                                    radius * (1 - std::cos(p.x / radius)), p.y}
                                             : Vec3{p.x, 0, p.y});
        };
        for (size_t c = 0; c < text.size(); c++)
            for (auto g : glyphs) {
                if (g[0] != text[c]) continue;
                float left = (float(c) - .5f * text.size()) * pitch + .8f * cell;
                for (size_t i = 2; i + 3 < g.size(); i += 2) {
                    if (g[i + 2] == ' ') {
                        i++;
                        continue;
                    }
                    Vec2 a{left + (g[i] - '0') * cell, (g[i + 1] - '0') * cell};
                    Vec2 b{left + (g[i + 2] - '0') * cell, (g[i + 3] - '0') * cell};
                    Vec2 u = (b - a) * (1 / length(b - a)), v{-u.y, u.x};
                    a = a - u * w;
                    b = b + u * w;
                    int n = std::max(1, int(length(b - a) / .07f));
                    for (int k = 0; k <= n; k++) {
                        Vec2 p = a + (b - a) * (float(k) / n);
                        put(p - v * w);
                        put(p + v * w);
                        uint32_t q = m.positions.size();
                        if (k) m.indices.insert(m.indices.end(), {q - 4, q - 2, q - 1, q - 4, q - 1, q - 3});
                    }
                }
            }
        add(m);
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
    InstanceGroup* gratings = nullptr;
    // Bearing bars and cross rods with open cells, tiled as unit panels.
    void grating(Vec3 lo, Vec3 hi, PartId part, MaterialId mat, const Mat4& frame = {}) {
        if (!gratings) {
            Prototype p;
            p.name = "Bar grating panel";
            Brush b{&p.meshes.emplace_back(), part};
            for (int i = 0; i < 28; i++) b.box({0, (i + .5f) / 28 - .5f, -.016f}, {1, .006f, .032f}, mat);
            for (int i = 0; i < 9; i++) b.box({(i + .5f) / 9 - .5f, 0, -.005f}, {.008f, 1, .008f}, mat);
            gratings = &repeated(std::move(p));
        }
        Vec3 d = hi - lo;
        int nx = std::max(1, int(std::round(d.x))), ny = std::max(1, int(std::round(d.y)));
        Vec3 s{d.x / nx, d.y / ny, 1};
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++)
                gratings->add(frame * at(lo.x + (i + .5f) * s.x, lo.y + (j + .5f) * s.y, lo.z) *
                                  Mat4::scale({s.x * .994f, s.y * .994f, 1}),
                              toned(.9f + .2f * hash_float(uint32_t(i * 7 + j * 131))));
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

constexpr float kRadius = 2.f, kPlinth = .34f, kSlab = .06f, kThick = .26f;

struct TankFarm : Site {
    using Site::Site;
    float hx = clampf(params.get_float("length", 16) * .5f, 7.6f, 12);
    float hy = clampf(params.get_float("width", 12) * .5f, 5.7f, 9);
    float tall = clampf(params.get_float("tank_height", 6), 4, 9);
    float curb = clampf(params.get_float("bund_height", 1.15f), .7f, 1.8f);
    float eave = kPlinth + tall, deck = eave + .22f;
    std::array<Vec2, 4> tanks{{{-5.1f, 2.88f}, {-.72f, 2.88f}, {-5.1f, -2.88f}, {-.72f, -2.88f}}};
    float stile = 4.75f;

    PartId bund = asset.register_part("Containment wall and floor", "structure.containment");
    PartId steps = asset.register_part("Concrete stair crossover", "building.stairs");
    PartId shell = asset.register_part("Tank shells", "industrial.tank");
    PartId roofs = asset.register_part("Tank roofs and fittings", "industrial.tank_roof");
    PartId walk = asset.register_part("Catwalk bridge", "infrastructure.walkway");
    PartId rails = asset.register_part("Guardrails and ladders", "infrastructure.barrier");
    PartId piping = asset.register_part("Process manifold", "industrial.pipe");
    PartId valves = asset.register_part("Valves and instruments", "industrial.valve");
    PartId pumps = asset.register_part("Transfer pump skid", "industrial.machinery");
    PartId signs = asset.register_part("Hazard placards", "building.sign");
    PartId yard = asset.register_part("Perimeter gravel", "ground.gravel");
    PartId grass = asset.register_part("Verge weeds", "vegetation.grass");

    MaterialId cast = finish("bund_concrete", B::CastConcrete, {.25f, .24f, .21f}, .27f, .8f, 0, D::LimeMortar,
                             {.1f, .09f, .075f});
    MaterialId floor = finish("coated_slab", B::WeatheredConcrete, {.2f, .19f, .17f}, .22f, .72f, 0, D::AsphaltPaving);
    MaterialId gravel = finish("bund_gravel", B::GravelRoad, {.18f, .16f, .135f}, .22f, .9f, 0, D::SoilGravel);
    MaterialId inox = finish("pickled_stainless", B::GalvanizedSteel, {.46f, .45f, .43f}, .5f, .34f, .92f,
                             D::CorrugatedMetal, {.19f, .16f, .125f});
    MaterialId enamel = finish("tank_enamel", B::StandingSeamSteel, {.6f, .6f, .56f}, .6f, .42f, 0, D::CorrugatedMetal,
                               {.2f, .13f, .08f});
    MaterialId marine = finish("sea_green_enamel", B::StandingSeamSteel, {.13f, .245f, .235f}, .36f, .42f, 0,
                               D::CorrugatedMetal, {.12f, .1f, .07f});
    MaterialId cabinet = finish("cabinet_grey", B::StandingSeamSteel, {.42f, .425f, .4f}, .45f, .5f, 0, D::LimeMortar);
    MaterialId zinc = finish("walkway_zinc", B::GalvanizedSteel, {.3f, .315f, .325f}, .24f, .5f, .75f,
                             D::CorrugatedMetal, {.16f, .11f, .07f});
    MaterialId yellow = finish("guard_yellow", B::StandingSeamSteel, {.68f, .37f, .025f}, .6f, .45f, 0, D::None);
    MaterialId blue = finish("pump_blue", B::StandingSeamSteel, {.025f, .1f, .24f}, .2f, .4f, 0, D::None);
    MaterialId red = finish("handwheel_red", B::StandingSeamSteel, {.42f, .03f, .02f}, .5f, .42f, 0, D::None);
    MaterialId green = finish("safety_green", B::StandingSeamSteel, {.03f, .24f, .09f}, .38f, .42f, 0, D::None);
    MaterialId white = finish("placard_white", B::StandingSeamSteel, {.64f, .64f, .6f}, .62f, .5f, 0, D::None);
    MaterialId black = finish("placard_black", B::StandingSeamSteel, {.02f, .02f, .021f}, .03f, .5f, 0, D::None);
    MaterialId iron = finish("carbon_steel", B::StandingSeamSteel, {.09f, .088f, .084f}, .13f, .55f, .4f,
                             D::CorrugatedMetal, {.17f, .06f, .02f});
    MaterialId dark = mat_id(B::DarkInterior);

    InstanceGroup* bolts = nullptr;

    // Lift lines, form ties and runoff on the poured faces. Wicking darkens the lowest course.
    Vec4 poured(Vec3 p, Vec3 n) const {
        Vec4 c = grey({.262f, .25f, .22f}, .28f);
        float along = std::abs(n.x) > .7f ? p.y : p.x;
        float wash = streaks(p + Vec3(3.1f), .14f, 1.4f), broad = fbm(p * .7f, 3);
        float top = smoothstep(curb - .75f, curb, p.z);
        float sheet = std::abs(along / 1.22f - std::round(along / 1.22f)) * 1.22f;
        c = gain(c, 1 + .28f * broad + .16f * wash);
        if (std::abs(n.z) < .5f) {
            c = gain(c, 1 - .2f * smoothstep(.05f, .01f, sheet));
            c = mix(c, grey({.082f, .076f, .062f}, .1f), saturate(wear * (.12f + top) * (.3f + 1.9f * wash)));
            c = mix(c, grey({.085f, .078f, .058f}, .13f), .75f * smoothstep(.42f + .4f * broad, .0f, p.z));
        } else
            c = mix(c, grey({.12f, .113f, .09f}, .17f), saturate(wear * (.35f + 1.2f * fbm(p * 3.1f, 3))));
        return c;
    }

    void containment() {
        auto a = group("Bund wall", bund);
        auto wall = [&](Vec3 from, Vec3 to) {
            float len = length(to - from), low = -.75f, high = curb - .05f;
            auto s = a.along(from, to);
            Mat4 local = s.frame * at(0, 0, (low + high) / 2);
            Mesh m = plate_box({len, kThick, high - low}, {int(len / .1f), 2, 18}, cast, bund);
            geom_ops::append_mesh(*a.mesh, stain(m, local, [&](Vec3 p, Vec3 n) { return poured(p, n); }), local);
            // Chamfered crown, slightly proud of the pour below.
            Mat4 cap = s.frame * at(0, 0, curb - .03f);
            Mesh crown = geom_ops::make_beveled_box({len / 2 + .015f, kThick / 2 + .008f, .04f}, .025f, cast, bund);
            geom_ops::append_mesh(*a.mesh, stain(crown, cap, [&](Vec3 p, Vec3 n) { return poured(p, n); }), cap);
        };
        float x = hx - kThick / 2, y = hy - kThick / 2;
        for (float s : {-1.f, 1.f}) {
            wall({-hx, s * y, 0}, {hx, s * y, 0});
            wall({s * x, -hy + kThick, 0}, {s * x, hy - kThick, 0});
        }
        auto ties = group("Form tie plugs and movement joints", bund);
        for (float s : {-1.f, 1.f}) {
            for (float u = -hx + .6f; u < hx; u += 1.22f)
                for (float z : {.28f, .82f})
                    ties.pipe({u, s * (hy - .004f), z}, {u, s * (hy + .002f), z}, .022f, iron, 10);
            for (float v = -hy + .6f; v < hy; v += 1.22f)
                for (float z : {.28f, .82f})
                    ties.pipe({s * (hx - .004f), v, z}, {s * (hx + .002f), v, z}, .022f, iron, 10);
            for (float u : {-hx / 2, 0.f, hx / 2}) ties.box({u, s * hy, curb / 2 - .1f}, {.018f, .008f, curb}, black);
        }

        std::array<Vec4, 9> spill;
        Rng r(seed.child("spill"));
        for (auto& q : spill) {
            float u = r.range(2, hx - 1), v = r.range(-3.4f, 3.4f), size = r.range(.18f, .75f);
            q = {u, v, size, r.uniform()};
        }
        Vec2 sump{hx - .85f, -hy + .95f};
        surface("Falls to the sump", bund, floor, {-hx + .2f, -hy + .2f}, {hx - .2f, hy - .2f}, .068f,
                [&](Vec2 p, Vec4& c, float& wet) {
                    Vec3 q{p.x, p.y, 0};
                    float broad = fbm(q * .5f, 4), fine = fbm(q * 5, 3);
                    c = gain(grey({.215f, .206f, .182f}, .23f), 1 + .34f * broad + .22f * fine);
                    float jx = std::abs(p.x / 4 - std::round(p.x / 4)) * 4, jy = std::abs(p.y) + .0f;
                    float joint = smoothstep(.05f, .015f, std::min(jx, jy));
                    c = gain(c, 1 - .5f * joint);
                    // Tide marks ring each plinth where rinse water dried.
                    for (size_t i = 0; i < tanks.size(); i++) {
                        float d = length(p - tanks[i]) - kRadius - .2f + .22f * broad;
                        float ring = std::exp(-std::pow((d - .16f) / .07f, 2.f));
                        Vec4 salt = i % 2 ? grey({.29f, .15f, .06f}, .27f) : grey({.4f, .4f, .36f}, .42f);
                        c = mix(c, salt, saturate(wear * (.62f + fine) * ring));
                        c = gain(c, 1 - .34f * smoothstep(.45f, 0, d));
                    }
                    for (auto s : spill) {
                        float d = length(p - Vec2{s.x, s.y}) / s.z + .9f * fine;
                        c = mix(c, s.w > .6f ? grey({.2f, .105f, .04f}, .2f) : grey({.035f, .032f, .028f}, .05f),
                                .85f * wear * smoothstep(1.1f, .25f, d));
                    }
                    float edge = std::min(hx - .26f - std::abs(p.x), hy - .26f - std::abs(p.y));
                    c = mix(c, grey({.075f, .067f, .048f}, .12f), .7f * smoothstep(.5f, 0, edge + .3f * fine));
                    float pool = length(p - sump) / 2.1f + .75f * broad + .15f * fine;
                    wet = smoothstep(1.05f, .55f, pool) * saturate(.35f + 1.3f * env.moisture);
                    c = gain(c, 1 - .42f * wet);
                    return kSlab + .0018f * fine - .02f * smoothstep(1.4f, 0, pool);
                });
        auto pit = group("Sump grate", bund);
        pit.box({sump.x, sump.y, kSlab - .02f}, {.72f, .72f, .05f}, iron, .008f);
        pit.box({sump.x, sump.y, kSlab + .006f}, {.6f, .6f, .02f}, dark);
        grating({sump.x - .3f, sump.y - .3f, kSlab + .03f}, {sump.x + .3f, sump.y + .3f, 0}, bund, zinc);
        // Raft edge carried down past the frost line.
        pit.box({0, 0, -.22f}, {2 * hx - .1f, 2 * hy - .1f, .48f}, cast);
    }

    void crossover() {
        auto a = group("Stile treads", steps, at(stile, hy - kThick / 2, 0));
        auto s = group("Stile guardrail", rails, at(stile, hy - kThick / 2, 0));
        auto pour = [&](Vec3 c, Vec3 size) {
            Mat4 xf = a.frame * Mat4::translation(c);
            Mesh m = geom_ops::make_beveled_box(size * .5f, .014f, cast, steps);
            geom_ops::append_mesh(*a.mesh, stain(m, xf, [&](Vec3 p, Vec3 n) {
                Vec4 t = gain(grey({.27f, .255f, .225f}, .29f), 1 + .4f * fbm(p * 2.2f, 3));
                float tread = n.z > .7f ? smoothstep(.5f, .1f, std::abs(p.x - stile)) : 0;
                return gain(t, 1 - .22f * wear * tread - (n.z > .7f ? 0 : .12f));
            }), xf);
        };
        constexpr int flights = 6;
        float rise = curb / flights, going = .28f, wide = 1.25f, half = .42f;
        pour({0, 0, (curb + .06f) / 2 - .2f}, {wide, 2 * half, curb + .06f + .4f});
        for (int side : {-1, 1}) {
            for (int i = 1; i < flights; i++) {
                float top = curb + .06f - i * rise, y = side * (half + (i - .5f) * going);
                pour({0, y, top / 2 - .2f}, {wide, going + .01f, top + .4f});
                s.box({0, y + side * (going / 2 - .035f), top + .002f}, {wide - .08f, .055f, .005f}, yellow);
            }
            for (float u : {-wide / 2 + .06f, wide / 2 - .06f}) {
                Vec3 top{u, side * half, curb + .06f}, foot{u, side * (half + 4.6f * going), .24f};
                for (float z : {.52f, .98f}) s.pipe(top + Z * z, foot + Z * z, .021f, yellow, 10);
                for (float t : {0.f, .5f, 1.f}) {
                    Vec3 p = lerp(top, foot, t);
                    s.pipe(p - Z * .12f, p + Z * .98f, .021f, yellow, 10);
                }
                if (side > 0)
                    for (float z : {.52f, .98f}) s.pipe({u, -half, curb + .06f + z}, top + Z * z, .021f, yellow, 10);
            }
        }
    }

    void tank(int id) {
        Vec2 c = tanks[id];
        bool steel = id == 0 || id == 3;
        MaterialId skin = steel ? inox : id == 1 ? enamel : marine;
        Mat4 home = at(c.x, c.y, 0);
        float inward = c.y > 0 ? -1.f : 1.f;
        Vec3 shift{7.3f * id, 2.1f, 0};
        auto base = group("Ring plinth", bund, home);
        base.drum(kRadius + .24f, kRadius + .22f, -.3f, kPlinth - .03f, cast, 64);
        base.drum(kRadius + .22f, kRadius + .19f, kPlinth - .03f, kPlinth, cast, 64);
        base.drum(kRadius + .07f, kRadius + .07f, kPlinth, kPlinth + .022f, steel ? zinc : iron, 64);

        Vec4 coat = steel        ? grey({.47f, .46f, .435f}, .5f)
                    : id == 1    ? grey({.6f, .6f, .56f}, .61f)
                                 : grey({.13f, .245f, .235f}, .36f);
        float strake = tall / 4;
        auto weather = [&](Vec3 p, Vec3 n) {
            Vec3 q = p + shift;
            float run = streaks(q, .11f, 3.2f), broad = fbm(q * .8f, 3), z = p.z - kPlinth;
            Vec4 t = gain(coat, 1 + (steel ? .15f : .09f) * broad + .07f * std::sin(9.f * std::floor(z / strake) + id));
            if (steel) {
                // Weld heat leaves a straw and blue halo either side of each girth seam.
                float seam = std::abs(z / strake - std::round(z / strake)) * strake;
                t = mix(t, grey({.33f, .25f, .16f}, .42f), .55f * smoothstep(.055f, .012f, seam));
                t = mix(t, grey({.2f, .19f, .175f}, .24f), saturate(wear * (.1f + 1.1f * run)));
            } else {
                float fall = smoothstep(eave - 2.6f, eave, p.z);
                t = mix(t, grey({.27f, .135f, .06f}, .27f), saturate(wear * (1.5f * run - .28f) * (.25f + fall)));
                t = mix(t, grey({.17f, .155f, .125f}, .2f), saturate(wear * (.18f + .5f * broad + .5f * run)));
                float chip = fbm(q * 6.5f, 3) + .35f * smoothstep(.5f, 0, z);
                t = mix(t, grey({.17f, .062f, .024f}, .18f), smoothstep(.62f - .22f * wear, .68f - .2f * wear, chip));
            }
            t = mix(t, grey({.13f, .115f, .088f}, .16f), .55f * wear * smoothstep(.8f + broad, .02f, z));
            if (n.z > .5f) t = gain(t, 1 - .2f * wear * (.6f + fbm(q * 1.9f, 4)));
            return t;
        };
        auto body = group("Tank shell", shell, home);
        Mesh wall = barrel(kRadius, kPlinth + .02f, eave, 112, 56, skin, shell);
        geom_ops::append_mesh(*body.mesh, stain(wall, home, weather), home);
        std::vector<Vec2> crown;
        for (int i = 0; i <= 12; i++) {
            // Torispherical head: tight knuckle into a shallow dish.
            float t = i / 12.f;
            float r = t < .34f ? kRadius - .16f * (1 - std::cos(t / .34f * kHalfPi)) : lerpf(kRadius - .16f, .001f, (t - .34f) / .66f);
            float z = t < .34f ? .13f * std::sin(t / .34f * kHalfPi) : .13f + .3f * (1 - std::pow(r / (kRadius - .16f), 2.f));
            crown.push_back({r, eave + z});
        }
        geom_ops::append_mesh(*body.mesh, stain(lathe(crown, 112, skin, roofs), home, weather), home);

        auto trim = group("Weld beads and stiffeners", shell, home);
        for (int i = 1; i < 4; i++) {
            float z = kPlinth + i * strake;
            trim.add(lathe({{kRadius, z - .008f}, {kRadius + .005f, z}, {kRadius, z + .008f}}, 96, skin, shell));
        }
        for (int i = 0; i < 4; i++) {
            float z = kPlinth + (i + .5f) * strake;
            for (int k = 0; k < 2; k++)
                trim.in(turn(.7f + 1.9f * i + kPi * k)).box({kRadius + .001f, 0, z}, {.008f, .012f, strake}, skin);
        }
        trim.add(lathe({{kRadius, eave - .09f}, {kRadius + .065f, eave - .085f}, {kRadius + .065f, eave - .075f},
                        {kRadius, eave - .07f}}, 96, skin, shell));
        for (int i = 0; i < 12; i++) {
            auto lug = trim.in(turn(kTwoPi * i / 12 + .13f));
            lug.box({kRadius + .09f, 0, kPlinth + .1f}, {.16f, .012f, .2f}, steel ? zinc : iron);
            lug.box({kRadius + .1f, 0, kPlinth + .21f}, {.16f, .13f, .016f}, steel ? zinc : iron);
            lug.pipe({kRadius + .12f, 0, kPlinth - .02f}, {kRadius + .12f, 0, kPlinth + .27f}, .016f, zinc, 6);
        }

        // Ring rail opens where the bridge lands.
        auto guard = group("Roof guardrail", rails, home);
        constexpr int bays = 14;
        float gate = inward > 0 ? kHalfPi : -kHalfPi;
        for (int i = 0; i < bays; i++) {
            float a = gate + .24f + (kTwoPi - .48f) * i / (bays - 1);
            float b = gate + .24f + (kTwoPi - .48f) * (i + 1) / (bays - 1);
            Vec3 p = polar(a, kRadius - .05f, eave + .02f), q = polar(b, kRadius - .05f, eave + .02f);
            guard.pipe(p, p + Z * 1.1f, .019f, yellow);
            if (i + 1 == bays) break;
            for (float z : {.56f, 1.1f}) {
                Vec3 mid = polar((a + b) / 2, kRadius - .02f, eave + .02f + z);
                guard.pipe(p + Z * z, mid, .019f, yellow);
                guard.pipe(mid, q + Z * z, .019f, yellow);
            }
        }

        auto top = group("Roof nozzles", roofs, home);
        auto crownZ = [&](float r) { return eave + .13f + .3f * (1 - std::pow(r / (kRadius - .16f), 2.f)); };
        auto hatch = top.in(at(-.85f, .35f * inward, crownZ(.92f)));
        hatch.drum(.31f, .31f, -.12f, .16f, skin, 32);
        hatch.drum(.39f, .39f, .16f, .2f, zinc, 32);
        hatch.drum(.38f, .36f, .205f, .245f, zinc, 32);
        for (int i = 0; i < 16; i++) bolts->add(hatch.frame * Mat4::translation(polar(i * kTwoPi / 16, .345f, .245f)));
        hatch.box({-.42f, 0, .22f}, {.12f, .1f, .05f}, zinc);
        hatch.pipe({.1f, 0, .245f}, {.1f, 0, .32f}, .01f, iron, 6);
        hatch.pipe({-.1f, 0, .245f}, {-.1f, 0, .32f}, .01f, iron, 6);
        hatch.pipe({-.1f, 0, .32f}, {.1f, 0, .32f}, .01f, iron, 6);
        // Gooseneck vent, relief valve and radar gauge.
        float z0 = crownZ(.2f);
        top.elbowed({{.1f, 0, z0 - .1f}, {.1f, 0, z0 + .75f}, {.5f, 0, z0 + .75f}, {.5f, 0, z0 + .5f}}, .075f, .16f, skin, 18);
        top.flange({.1f, 0, z0 + .14f}, Z, .08f, zinc, iron);
        float z1 = crownZ(1);
        auto relief = top.in(at(.72f, -.7f * inward, z1));
        relief.drum(.06f, .06f, -.12f, .2f, skin, 16);
        relief.drum(.13f, .13f, .2f, .23f, zinc, 18);
        relief.drum(.17f, .15f, .23f, .38f, steel ? zinc : red, 20);
        relief.drum(.19f, .05f, .4f, .48f, zinc, 20);
        auto gauge = top.in(at(.9f, .55f * inward, z1));
        gauge.drum(.045f, .045f, -.12f, .22f, skin, 14);
        gauge.drum(.1f, .1f, .22f, .25f, zinc, 16);
        gauge.drum(.075f, .075f, .25f, .42f, blue, 16);
        gauge.pipe({-.02f, 0, .36f}, {.12f, 0, .36f}, .05f, blue, 12);

        fittings(id, steel, skin, inward);
    }

    void fittings(int id, bool steel, MaterialId skin, float inward) {
        Vec2 c = tanks[id];
        // Face outward from the tank wall at the given bearing, X to the viewer's right.
        auto facing = [&](Brush b, float bearing) {
            return b.in(turn(bearing + kHalfPi) * at(0, -kRadius, 0));
        };
        auto side = group("Shell manway", shell, at(c.x, c.y, 0));
        auto hatch = facing(side, c.y > 0 ? 1.95f : -2.3f);
        hatch.pipe({0, .1f, 1.05f}, {0, -.2f, 1.05f}, .32f, skin, 36);
        hatch.pipe({0, -.2f, 1.05f}, {0, -.235f, 1.05f}, .41f, skin, 36);
        hatch.pipe({0, -.24f, 1.05f}, {0, -.275f, 1.05f}, .41f, zinc, 36);
        for (int i = 0; i < 18; i++) {
            Vec3 d = polar(i * kTwoPi / 18, .365f);
            bolts->add(hatch.frame * Mat4::from_basis(X, Z, -Y, {d.x, -.275f, 1.05f + d.y}));
        }
        hatch.elbowed({{.46f, -.2f, 1.f}, {.46f, -.2f, 1.62f}, {0, -.2f, 1.62f}, {0, -.2f, 1.45f}}, .022f, .12f, zinc, 10);

        auto label = group("Tank number and placard", signs, at(c.x, c.y, 0));
        std::string number = "T-10" + std::to_string(id + 1);
        MaterialId ink = id == 2 ? white : black;
        // Only the outer pair can be read from the end wall.
        std::vector<float> bearings{c.y > 0 ? 1.25f : -1.25f};
        if (id % 2 == 0) bearings.push_back(c.y > 0 ? 2.9f : -2.9f);
        for (float bearing : bearings)
            facing(label, bearing).in(at(0, -.006f, kPlinth + .55f * tall)).letter(number, .52f, ink, kRadius + .006f);
        for (float bearing : bearings) {
            auto card = facing(label, bearing).in(at(0, -.02f, kPlinth + .37f * tall));
            std::array<MaterialId, 4> tones{white, blue, red, yellow};
            for (int k = 0; k < 4; k++) {
                Vec3 d = Mat4::rotation_y(k * kHalfPi).transform_vector(-Z * .15f);
                card.in(Mat4::translation(d) * Mat4::rotation_y(kPi / 4)).box({}, {.205f, .012f, .205f}, tones[k]);
            }
        }

        // Magnetic level gauge between two instrument nozzles.
        auto level = facing(group("Level gauge", valves, at(c.x, c.y, 0)), c.y > 0 ? .55f : -.62f);
        for (float z : {.75f, eave - .6f}) {
            level.pipe({0, .05f, z}, {0, -.16f, z}, .022f, skin, 10);
            level.flange({0, -.08f, z}, Y, .026f, zinc, iron);
        }
        level.pipe({0, -.18f, .55f}, {0, -.18f, eave - .4f}, .034f, zinc, 14);
        level.box({0, -.222f, eave / 2 + .1f}, {.03f, .012f, eave - 1.5f}, white);
        level.box({0, -.23f, .75f + .3f * (eave - 1.4f)}, {.02f, .006f, .6f * (eave - 1.4f)}, red);

        // Fill line climbs the shell and turns down into a roof nozzle.
        auto lines = group("Fill and suction lines", piping);
        auto body = group("Block valves", valves);
        float lane = (id % 2 ? .17f : .5f) * -inward;
        float feed = c.x + (id % 2 ? .95f : -.55f);
        float wall = c.y + inward * std::sqrt(kRadius * kRadius - (feed - c.x) * (feed - c.x));
        float riser = wall + inward * .17f;
        lines.elbowed({{feed, riser, .5f}, {feed, riser, eave + .62f}, {feed, wall - inward * .42f, eave + .62f},
                       {feed, wall - inward * .42f, eave - .02f}}, .057f, .2f, skin, 16);
        for (float z = 1.5f; z < eave - .3f; z += 1.6f) {
            lines.box({feed, riser - inward * .1f, z}, {.05f, .2f, .05f}, zinc);
            lines.box({feed, riser, z}, {.15f, .15f, .035f}, zinc);
        }
        lines.flange({feed, wall - inward * .42f, eave + .28f}, Z, .06f, zinc, iron);
        // Suction nozzle, gate valve, drop to the header rack.
        float draw = c.x + (id % 2 ? .1f : .4f), z = .82f, nose = c.y + inward * kRadius, axis = lane;
        lines.pipe({draw, nose - inward * .1f, z}, {draw, nose + inward * .18f, z}, .084f, skin, 20);
        lines.flange({draw, nose + inward * .16f, z}, Y, .088f, zinc, iron);
        gate(body, {draw, nose + inward * .33f, z}, Y);
        lines.elbowed({{draw, nose + inward * .47f, z}, {draw, axis, z}, {3.7f, axis, z}, {4.7f, axis, z}}, .07f, .16f, skin, 16);
        lines.elbowed({{feed, riser, .5f}, {feed, axis * .5f, .5f}, {4.3f, axis * .5f, .5f}}, .05f, .14f, skin, 14);
    }

    void gate(Brush b, Vec3 p, Vec3 axis) {
        b.flange(p - axis * .13f, axis, .07f, iron, zinc);
        b.flange(p + axis * .13f, axis, .07f, iron, zinc);
        b.pipe(p - axis * .13f, p + axis * .13f, .085f, blue, 16);
        b.pipe(p, p + Z * .24f, .066f, blue, 16);
        b.pipe(p + Z * .2f, p + Z * .225f, .11f, blue, 16);
        for (float s : {-.045f, .045f}) b.pipe(p + X * s + Z * .22f, p + X * s + Z * .42f, .011f, iron, 6);
        b.pipe(p + Z * .22f, p + Z * .56f, .012f, zinc, 8);
        b.pipe(p + Z * .41f, p + Z * .44f, .06f, blue, 14);
        Vec3 hub = p + Z * .45f;
        for (int i = 0; i < 20; i++)
            b.pipe(hub + polar(i * kTwoPi / 20, .15f), hub + polar((i + 1) * kTwoPi / 20, .15f), .012f, red, 6);
        for (int i = 0; i < 4; i++) b.pipe(hub, hub + polar(i * kHalfPi + .4f, .15f), .009f, red, 6);
    }

    void manifold() {
        auto a = group("Rack supports", piping);
        for (float x : {-4.f, -1.9f, .4f, 2.4f, 4.1f}) {
            for (float y : {-.64f, .64f}) {
                a.box({x, y, .36f}, {.075f, .075f, .66f}, zinc);
                a.box({x, y, kSlab + .01f}, {.2f, .2f, .016f}, zinc);
                for (float u : {-.07f, .07f}) bolts->add(at(x + u, y + u, kSlab + .018f));
            }
            a.box({x, 0, .7f}, {.07f, 1.42f, .075f}, zinc);
            a.box({x, 0, .41f}, {.06f, 1.3f, .06f}, zinc);
        }
        // Common discharge header leaves over the bund for the tanker bay.
        auto out = group("Discharge", piping);
        MaterialId line = inox;
        for (float y : {-1.12f, 1.12f}) {
            out.elbowed({{5.62f, y, .74f}, {5.62f, y, 1.75f}, {6.7f, y, 1.75f}, {6.7f, 0, 1.75f}}, .056f, .18f, line, 16);
            out.flange({5.62f, y, 1.42f}, Z, .06f, zinc, iron);
        }
        out.elbowed({{6.7f, 1.16f, 1.75f}, {6.7f, -.6f, 1.75f}, {hx + .55f, -.6f, 1.75f}, {hx + .55f, -.6f, .72f}}, .07f, .2f, line, 18);
        out.flange({hx - .42f, -.6f, 1.75f}, X, .074f, zinc, iron);
        out.flange({hx + .55f, -.6f, .84f}, Z, .074f, zinc, iron);
        out.pipe({hx + .55f, -.6f, .72f}, {hx + .55f, -.6f, .6f}, .09f, red, 18);
        // Blind ends leave room for a third pump.
        out.flange({6.7f, 1.2f, 1.75f}, Y, .072f, zinc, iron);
        for (float y : {-.5f, -.17f, .17f, .5f}) out.flange({4.72f, y, .82f}, X, .072f, zinc, iron);
        for (float x : {6.7f, hx + .35f}) {
            float base = x > hx ? -.3f : kSlab;
            out.box({x, -.6f, (base + 1.66f) / 2}, {.07f, .07f, 1.66f - base}, zinc);
            out.box({x, -.6f, 1.655f}, {.18f, .18f, .02f}, zinc);
        }
        auto v = group("Discharge valves", valves);
        gate(v, {5.62f, -1.12f, 1.08f}, Z);
        gate(v, {5.62f, 1.12f, 1.08f}, Z);
        // Loading drip tray outside the wall.
        out.box({hx + .55f, -.6f, .04f}, {.7f, .9f, .16f}, cast, .015f);
        out.box({hx + .55f, -.6f, .124f}, {.56f, .76f, .006f}, dark);
    }

    void skid() {
        auto a = group("Pump sets", pumps);
        for (float y : {-1.12f, 1.12f}) {
            float x = 5.62f;
            a.box({x + .45f, y, .14f}, {2.1f, .86f, .3f}, cast, .02f);
            for (float s : {-.27f, .27f}) a.box({x + .45f, y + s, .34f}, {1.8f, .08f, .1f}, iron);
            a.box({x + .45f, y, .4f}, {1.8f, .62f, .018f}, iron);
            // End-suction volute, bearing frame, coupling guard and finned motor.
            float shaft = .74f;
            a.pipe({x - .09f, y, shaft}, {x + .09f, y, shaft}, .21f, blue, 32);
            a.pipe({x - .13f, y, shaft}, {x + .13f, y, shaft}, .15f, blue, 28);
            a.pipe({x, y + .06f, shaft}, {x, y + .06f, shaft + .2f}, .075f, blue, 18);
            a.pipe({x - .3f, y, shaft}, {x - .1f, y, shaft}, .08f, blue, 18);
            a.flange({x - .3f, y, shaft}, X, .078f, blue, zinc);
            a.pipe({x + .12f, y, shaft}, {x + .42f, y, shaft}, .085f, blue, 20);
            a.box({x + .02f, y, .55f}, {.16f, .3f, .3f}, blue, .02f);
            a.box({x + .33f, y, .56f}, {.07f, .2f, .3f}, blue, .01f);
            a.pipe({x + .42f, y, shaft}, {x + .62f, y, shaft}, .11f, yellow, 20);
            a.pipe({x + .62f, y, shaft}, {x + 1.18f, y, shaft}, .165f, green, 28);
            for (int i = 0; i < 22; i++) {
                Vec3 d = polar(i * kTwoPi / 22 + .1f);
                auto f = a.in(Mat4::from_basis(X, {0, d.x, d.y}, cross(X, Vec3{0, d.x, d.y}), {x + .9f, y, shaft}));
                f.box({0, .177f, 0}, {.5f, .032f, .007f}, green);
            }
            a.pipe({x + 1.18f, y, shaft}, {x + 1.27f, y, shaft}, .185f, green, 28);
            a.box({x + .85f, y, .925f}, {.2f, .17f, .11f}, green, .012f);
            for (float s : {-.16f, .16f}) a.box({x + .9f, y + s, .49f}, {.34f, .05f, .16f}, green);
            // Suction reducer back to the header rack.
            float lane = y > 0 ? .5f : -.5f;
            auto p = group("Pump suction", piping);
            p.elbowed({{4.5f, lane, .82f}, {4.5f, y, .82f}, {4.95f, y, .76f}, {x - .28f, y, shaft}}, .07f, .16f, inox, 16);
            p.elbowed({{4.7f, .17f * (y > 0 ? 1 : -1), .82f}, {4.5f, .17f * (y > 0 ? 1 : -1), .82f}, {4.5f, y * .8f, .82f}},
                      .07f, .1f, inox, 16);
            p.elbowed({{x + .85f, y + .1f, .93f}, {x + .85f, y + .5f, .93f}, {x + .85f, y + .5f, .1f}}, .016f, .08f, zinc, 8);
        }
        auto panel = a.in(at(hx - .62f, 2.7f, 0) * turn(-kHalfPi));
        for (float s : {-.36f, .36f}) panel.box({s, 0, .85f}, {.06f, .06f, 1.7f}, zinc);
        panel.box({0, -.02f, 1.36f}, {.86f, .26f, .8f}, cabinet, .012f);
        panel.box({0, -.155f, 1.36f}, {.8f, .02f, .74f}, cabinet, .008f);
        panel.box({0, -.03f, 1.8f}, {.96f, .4f, .03f}, zinc);
        for (float s : {-.2f, 0.f, .2f}) panel.pipe({s, -.16f, 1.52f}, {s, -.2f, 1.52f}, .03f, s < 0 ? red : green, 14);
        panel.box({.33f, -.18f, 1.3f}, {.03f, .04f, .14f}, black);
        for (float s : {-.2f, 0.f, .2f}) panel.pipe({s, 0, .1f}, {s, 0, .96f}, .021f, zinc);

        // Drench shower with eyewash bowl.
        auto w = group("Emergency shower", pumps, at(hx - 1.2f, 4.7f, kSlab));
        w.pipe({}, Z * 2.3f, .024f, green, 12);
        w.drum(.12f, .12f, 0, .015f, green);
        w.elbowed({{0, 0, 2.2f}, {0, 0, 2.32f}, {-.5f, 0, 2.32f}, {-.5f, 0, 2.2f}}, .021f, .06f, green, 12);
        w.in(at(-.5f, 0, 0)).drum(.13f, .04f, 2.12f, 2.21f, yellow, 20);
        w.elbowed({{0, 0, 1.f}, {-.2f, 0, 1.f}, {-.3f, 0, 1.05f}}, .018f, .04f, green, 10);
        w.in(at(-.32f, 0, 1.f)).drum(.06f, .15f, 0, .08f, yellow, 24);
        w.box({0, -.03f, 1.75f}, {.26f, .012f, .26f}, green);
        w.in(at(0, -.04f, 1.75f) * turn(kPi)).box({}, {.2f, .006f, .06f}, white);
        // Absorbent bin.
        auto k = group("Spill kit", pumps, at(hx - 1.15f, -3.3f, kSlab) * turn(.12f));
        k.box({0, 0, .42f}, {.58f, .62f, .78f}, yellow, .035f);
        k.box({0, 0, .85f}, {.64f, .7f, .1f}, yellow, .03f);
        for (float s : {-.24f, .24f}) k.pipe({s - .03f, -.32f, .1f}, {s + .03f, -.32f, .1f}, .1f, black, 18);
    }

    void bridge() {
        auto frame = group("Bridge steelwork", walk);
        auto guard = group("Bridge guardrail", rails);
        float half = .44f, start = tanks[0].x - .55f, stop = 3.35f;
        grating({start, -half, deck}, {stop, half, deck}, walk, zinc);
        for (float s : {-1.f, 1.f}) {
            frame.box({(start + stop) / 2, s * half, deck - .1f}, {stop - start, .06f, .2f}, zinc);
            frame.box({(start + stop) / 2, s * (half - .03f), deck - .19f}, {stop - start, .1f, .012f}, zinc);
        }
        for (float x = start; x < stop; x += 1.05f) frame.box({x, 0, deck - .09f}, {.05f, 2 * half, .1f}, zinc);
        for (float x : {-2.9f, stop - .12f}) {
            for (float s : {-1.f, 1.f}) {
                frame.box({x, s * (half + .02f), deck / 2 - .1f}, {.11f, .11f, deck - .1f}, zinc);
                frame.box({x, s * (half + .02f), kSlab + .06f}, {.32f, .32f, .13f}, cast, .012f);
                for (float u : {-.1f, .1f}) bolts->add(at(x + u, s * (half + .02f) + u, kSlab + .125f));
            }
            for (float z = 1.5f; z + 1.6f < deck; z += 1.6f) {
                frame.bar({x, -half, z}, {x, half, z + 1.5f}, .05f, .05f, zinc);
                frame.bar({x, half, z}, {x, -half, z + 1.5f}, .05f, .012f, zinc);
                frame.box({x, 0, z}, {.06f, 2 * half, .06f}, zinc);
            }
        }
        // Railing is interrupted at the landing onto each roof.
        for (float s : {-1.f, 1.f}) {
            float from = start;
            for (int i = 0; i < 2; i++) {
                float x = tanks[i].x;
                float gap = .42f;
                if (x - gap > from + .1f) guard.railing({{from, s * half, deck}, {x - gap, s * half, deck}}, yellow);
                float edge = s * (std::abs(tanks[i].y) - kRadius + .22f);
                float lo = std::min(s * half, edge), hi = std::max(s * half, edge);
                grating({x - gap, lo, deck}, {x + gap, hi, deck}, walk, zinc);
                for (float k : {-1.f, 1.f}) {
                    frame.box({x + k * gap, (lo + hi) / 2, deck - .08f}, {.05f, hi - lo, .15f}, zinc);
                    guard.railing({{x + k * gap, s * half, deck}, {x + k * gap, edge, deck}}, yellow);
                }
                from = x + gap;
            }
            guard.railing({{from, s * half, deck}, {stop, s * half, deck}}, yellow);
        }
        guard.railing({{start, -half, deck}, {start, half, deck}}, yellow);
        auto climb = group("Access ladder", rails, at(stop, 0, 0) * turn(kHalfPi) * at(0, .18f, 0));
        climb.ladder(kSlab, deck, yellow);
        // Bulkhead lamps over the walkway.
        for (float x : {-2.9f, 2.9f}) {
            frame.pipe({x, half, deck}, {x, half, deck + 2.3f}, .024f, zinc, 10);
            frame.pipe({x, half, deck + 2.3f}, {x, 0, deck + 2.42f}, .02f, zinc, 10);
            frame.box({x, -.08f, deck + 2.41f}, {.2f, .42f, .07f}, zinc, .015f);
            frame.box({x, -.08f, deck + 2.37f}, {.16f, .36f, .012f}, white);
        }
        // Cable tray strapped below the grating.
        for (float s : {-.13f, .13f}) frame.box({(start + stop) / 2, s, deck - .3f}, {stop - start, .005f, .06f}, zinc);
        frame.box({(start + stop) / 2, 0, deck - .32f}, {stop - start, .12f, .035f}, black);
    }

    void verges() {
        Vec2 lo{-hx - 1.5f, -hy - 1.4f}, hi{hx + 1.7f, hy + 2.2f};
        surface("Perimeter strip", yard, gravel, lo, hi, .11f, [&](Vec2 p, Vec4& c, float& wet) {
            float d = verge(p, lo, hi, 1.1f);
            Vec3 q{p.x, p.y, 0};
            c = gain(grey({.185f, .165f, .138f}, .225f), 1 + .5f * fbm(q * .9f, 4));
            float path = smoothstep(.9f, .3f, std::abs(p.x - stile) + .3f * fbm(q * 2, 3)) * smoothstep(hy - .2f, hy + .5f, p.y);
            c = mix(c, grey({.125f, .098f, .068f}, .16f), .7f * path);
            float out = std::max(std::abs(p.x) - hx, std::abs(p.y) - hy);
            c = gain(c, 1 - .35f * smoothstep(.3f, 0, out));
            c = margin(c, p, d);
            wet = .4f * env.moisture * smoothstep(.4f, 0, out);
            if (out < -.3f) return -.45f;
            return feather(d) + .012f * fbm(q * 3, 3);
        });
        aggregate(yard);
        sprouts(grass);
        for (int i = 0; i < 5200; i++) {
            Rng r(seed.child("chip", i));
            float u = r.range(lo.x, hi.x), v = r.range(lo.y, hi.y), size = .009f + .034f * std::pow(r.uniform(), 3.f);
            if (std::max(std::abs(u) - hx, std::abs(v) - hy) < .03f || verge({u, v}, lo, hi, 1.1f) < 0) continue;
            if (u > hx && std::abs(v + .6f) < .5f) continue;
            if (std::abs(u - stile) < .65f && v < hy + 1.9f && v > 0) continue;
            stone(r, {u, v, 0}, size);
        }
        // Weeds hold the sheltered toe of the wall and the soil edge.
        for (int i = 0; i < 620; i++) {
            Rng r(seed.child("toe", i));
            float t = r.uniform() * 4, off = i % 3 ? .05f + .1f * r.uniform() : r.range(1.f, 1.5f);
            float s = 2 * (t - std::floor(t)) - 1, size = r.range(.35f, 1.f);
            int side = int(t);
            float k = side & 1 ? 1.f : -1.f;
            Vec3 p = side < 2 ? Vec3{s * hx, k * (hy + off), 0} : Vec3{k * (hx + off), s * hy, 0};
            if (std::abs(p.x - stile) < .75f && p.y > 0) continue;
            if (!r.chance(.5f + 1.3f * gradient_noise(p * .8f))) continue;
            weed(r, p, size);
        }
        grade(lo - Vec2(.4f), hi + Vec2(.4f), -.05f, 10, 2.9f);
    }

    void build() {
        Prototype p;
        p.name = "Hex nut";
        Brush b{&p.meshes.emplace_back(), valves};
        b.drum(.017f, .017f, 0, .006f, zinc, 10);
        b.drum(.014f, .013f, .006f, .022f, iron, 6);
        bolts = &repeated(std::move(p));
        containment();
        crossover();
        for (int i = 0; i < 4; i++) tank(i);
        manifold();
        skid();
        bridge();
        verges();
        deliver(265000);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "chemical_tank_farm_bund";
    out.category = "structure.industrial";
    TankFarm(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("chemical_tank_farm_bund", "structure.industrial",
                    "Bunded chemical tank farm with four vertical tanks, catwalk bridge, pipe manifold and pump skid",
                    generate)
