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
    // Diagonal black bars clipped to a panel in the local XZ plane, facing -Y.
    void hazard(float w, float h, MaterialId ink, float band = .09f) const {
        Mesh m;
        m.default_material = ink;
        m.default_part = part;
        m.double_sided = true;
        for (float x = -w / 2 - h; x < w / 2; x += 2 * band) {
            std::vector<Vec2> poly{{x, -h / 2}, {x + band, -h / 2}, {x + band + h, h / 2}, {x + h, h / 2}};
            for (float side : {-1.f, 1.f}) {
                std::vector<Vec2> kept;
                for (size_t i = 0; i < poly.size(); i++) {
                    Vec2 a = poly[i], b = poly[(i + 1) % poly.size()];
                    float da = side * a.x - w / 2, db = side * b.x - w / 2;
                    if (da <= 0) kept.push_back(a);
                    if ((da < 0) != (db < 0)) kept.push_back(a + (b - a) * (da / (da - db)));
                }
                poly = std::move(kept);
            }
            uint32_t base = m.positions.size();
            for (Vec2 p : poly) m.positions.push_back({p.x, 0, p.y});
            for (uint32_t i = 2; i < poly.size(); i++) m.indices.insert(m.indices.end(), {base, base + i - 1, base + i});
        }
        add(m);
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
    // Subdivided box whose faces are tinted in asset space.
    void coat(const Brush& b, Vec3 c, Vec3 size, float step, MaterialId mat, const Tint& tint) {
        std::array<int, 3> cuts;
        for (int i = 0; i < 3; i++) cuts[i] = std::max(1, int(std::ceil(size[i] / step)));
        Mat4 local = b.frame * Mat4::translation(c);
        geom_ops::append_mesh(*b.mesh, stain(plate_box(size, cuts, mat, b.part), local, tint), local);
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

constexpr float kSilo = 1.6f, kSiloBase = 4.9f, kSiloTop = 13.1f, kDeck = 7.7f;

struct BatchPlant : Site {
    using Site::Site;
    float hx = 9, hy = 5;
    float scale = clampf(params.get_float("silo_height", kSiloTop - kSiloBase), 5, 10);
    float siloTop = kSiloBase + scale;
    bool truckHere = params.get_float("mixer_truck", 1) > .5f;
    // Loading lane runs along Y beneath the weigh hoppers.
    float lane = -3.15f, siloY = -2.3f;
    std::array<float, 2> silos{-7.05f, .75f};
    float belt = 1.f, tail = 8.6f;

    PartId footings = asset.register_part("Footings and kerbs", "building.foundation");
    PartId shell = asset.register_part("Cement silo shells", "silo.wall");
    PartId crown = asset.register_part("Silo roofs and dust collectors", "silo.roof");
    PartId frame = asset.register_part("Structural steelwork", "structure.column");
    PartId hopper = asset.register_part("Weigh hoppers and chute", "industrial.hopper");
    PartId conveyor = asset.register_part("Inclined belt conveyor", "industrial.conveyor");
    PartId bins = asset.register_part("Aggregate bins", "industrial.bin");
    PartId heaps = asset.register_part("Stockpiled aggregate", "ground.gravel");
    PartId rails = asset.register_part("Ladders and guardrails", "infrastructure.barrier");
    PartId cabin = asset.register_part("Batch control cabin", "building.wall");
    PartId glass = asset.register_part("Cabin and cab glazing", "building.glass");
    PartId truck = asset.register_part("Transit mixer", "vehicle.body");
    PartId tires = asset.register_part("Mixer tires", "vehicle.wheel");
    PartId yard = asset.register_part("Batch yard slab", "ground.pavement");
    PartId grass = asset.register_part("Verge weeds", "vegetation.grass");

    MaterialId enamel = finish("silo_white", B::StandingSeamSteel, {.6f, .595f, .56f}, .6f, .5f, 0, D::LimeMortar);
    MaterialId white = finish("truck_white", B::StandingSeamSteel, {.62f, .62f, .6f}, .61f, .3f, 0, D::None);
    MaterialId steel = finish("plant_steel", B::StandingSeamSteel, {.2f, .215f, .215f}, .26f, .55f, 0, D::LimeMortar);
    MaterialId zinc = finish("plant_zinc", B::GalvanizedSteel, {.29f, .3f, .305f}, .24f, .52f, .7f, D::CorrugatedMetal,
                             {.2f, .17f, .13f});
    MaterialId bright = finish("collector_zinc", B::GalvanizedSteel, {.38f, .395f, .4f}, .28f, .42f, .85f,
                               D::CorrugatedMetal, {.2f, .18f, .15f});
    MaterialId yellow = finish("guard_yellow", B::StandingSeamSteel, {.62f, .34f, .025f}, .57f, .48f, 0, D::None);
    MaterialId blue = finish("plant_blue", B::StandingSeamSteel, {.03f, .1f, .21f}, .19f, .48f, 0, D::LimeMortar);
    MaterialId red = finish("signal_red", B::StandingSeamSteel, {.4f, .03f, .02f}, .48f, .42f, 0, D::None);
    MaterialId black = finish("chassis_black", B::StandingSeamSteel, {.022f, .022f, .023f}, .032f, .55f, 0, D::None);
    MaterialId rubber = finish("belt_rubber", B::AsphaltWeathered, {.03f, .029f, .028f}, .035f, .86f, 0, D::LimeMortar);
    MaterialId motor = finish("motor_grey", B::StandingSeamSteel, {.12f, .14f, .15f}, .17f, .48f, 0, D::None);
    MaterialId rim = finish("wheel_steel", B::GalvanizedSteel, {.4f, .4f, .39f}, .38f, .4f, .6f, D::None);
    MaterialId lens = finish("lamp_lens", B::StandingSeamSteel, {.6f, .6f, .57f}, .5f, .18f, 0, D::None);
    MaterialId amber = finish("amber_lens", B::StandingSeamSteel, {.6f, .2f, .015f}, .5f, .25f, 0, D::None);
    MaterialId block = finish("precast_block", B::CastConcrete, {.25f, .24f, .21f}, .27f, .84f, 0, D::LimeMortar);
    MaterialId paving = finish("batch_slab", B::WeatheredConcrete, {.24f, .23f, .205f}, .26f, .82f, 0, D::AsphaltPaving);
    MaterialId loose = finish("bulk_aggregate", B::GravelRoad, {.2f, .185f, .16f}, .23f, .92f, 0, D::SoilGravel);
    MaterialId pane = mat_id(B::ArchitecturalGlass), dark = mat_id(B::DarkInterior);

    InstanceGroup* bolts = nullptr;
    const Vec4 cement = grey({.33f, .315f, .28f}, .35f);

    // Everything downwind of the chute carries a cement bloom, heaviest on ledges.
    Tint dusty(Vec4 coat, float bias = 0) const {
        return [this, coat, bias](Vec3 p, Vec3 n) {
            Vec4 c = chipped(p, coat, .85f * wear, bias);
            float ledge = smoothstep(.2f, .9f, n.z);
            float dust = .22f + .4f * fbm(p * 1.3f, 3) + .55f * ledge;
            return mix(c, gain(cement, 1 + .3f * fbm(p * 6, 2)), saturate(wear * dust));
        };
    }

    void cement_silo(int id) {
        Mat4 home = at(silos[id], siloY, 0);
        auto legs = group("Silo bracing", frame, home);
        auto posts = group("Silo columns", frame, home);
        auto pads = group("Silo footing", footings, home);
        auto body = group("Silo barrel", shell, home);
        auto trim = group("Silo stiffeners", shell, home);
        auto gear = group("Dust collector", crown, home);
        float cone = 2.05f, throat = .16f, bottom = kSiloBase - 2.35f;
        Vec3 shift{13.f * id + 2.2f, 4.1f, 0};
        auto skin = [&](Vec3 p, Vec3 n) {
            Vec3 q = p + shift;
            float run = streaks(q, .13f, 3.8f), broad = fbm(q * .55f, 3);
            Vec4 c = gain(grey({.6f, .595f, .56f}, .6f), 1 + .1f * broad);
            float below = smoothstep(siloTop - 3.4f, siloTop, p.z);
            // Overfill leaves set cement down one side; joints weep rust.
            float side = saturate(.5f + .5f * std::cos(std::atan2(p.y - siloY, p.x - silos[id]) - 1.9f));
            c = mix(c, gain(cement, .8f + .4f * broad), saturate(wear * (.3f + below * side + 1.4f * run)));
            c = mix(c, grey({.17f, .15f, .12f}, .19f), saturate(wear * (.9f * run + .35f * broad) * (.35f + below)));
            float ring = std::fmod(p.z - kSiloBase + 20.5f, 2.05f);
            c = mix(c, grey({.27f, .13f, .055f}, .26f), saturate(wear * smoothstep(.55f, 0, 2.05f - ring) * (1.9f * run + .05f)));
            float chip = fbm(q * 6, 3);
            c = mix(c, grey({.16f, .06f, .024f}, .17f), smoothstep(.54f, .6f, chip + .1f * wear));
            if (n.z < -.2f) c = gain(c, .85f);
            return c;
        };
        std::vector<Vec2> outline;
        for (int i = 0; i <= 12; i++) outline.push_back({lerpf(throat, kSilo, i / 12.f), lerpf(bottom, kSiloBase - .3f, i / 12.f)});
        geom_ops::append_mesh(*body.mesh, stain(lathe(outline, 72, enamel, shell), home, skin), home);
        geom_ops::append_mesh(*body.mesh, stain(barrel(kSilo, kSiloBase - .3f, siloTop, 96, 64, enamel, shell), home, skin), home);
        std::vector<Vec2> lid{{kSilo + .04f, siloTop - .04f}, {kSilo + .04f, siloTop}, {1.1f, siloTop + .16f}, {.5f, siloTop + .3f}, {.001f, siloTop + .34f}};
        geom_ops::append_mesh(*body.mesh, stain(lathe(lid, 96, enamel, crown), home, dusty(grey({.58f, .575f, .54f}, .58f))), home);
        for (float z = kSiloBase - .3f + cone; z < siloTop; z += cone)
            trim.add(lathe({{kSilo, z - .05f}, {kSilo + .012f, z - .045f}, {kSilo + .012f, z + .045f}, {kSilo, z + .05f}}, 80, enamel, shell));
        trim.add(lathe({{kSilo, kSiloBase - .42f}, {kSilo + .13f, kSiloBase - .4f}, {kSilo + .13f, kSiloBase - .24f}, {kSilo, kSiloBase - .22f}}, 80, steel, shell));
        for (int i = 0; i < 24; i++) {
            Vec3 d = polar(i * kTwoPi / 24, kSilo + .07f, kSiloBase - .24f);
            bolts->add(home * Mat4::translation(d));
        }

        Tint coat = dusty(grey({.2f, .215f, .215f}, .26f), .02f);
        float r = 1.22f;
        for (float u : {-r, r})
            for (float v : {-r, r}) {
                pads.box({u, v, -.1f}, {.62f, .62f, .84f}, block, .025f);
                coatAt(posts, {u, v, (kSiloBase + .3f) / 2}, {.2f, .2f, kSiloBase - .3f}, coat);
                legs.box({u, v, .335f}, {.36f, .36f, .03f}, zinc);
                for (float k : {-.13f, .13f}) bolts->add(home * at(u + k, v + k, .35f) * Mat4::scale(1.4f));
                coatAt(posts, {u * .99f, v * .99f, kSiloBase - .05f}, {.26f, .26f, .5f}, coat);
            }
        for (float s : {-r, r})
            for (float z : {1.1f, 3.f}) {
                legs.bar({-r, s, z + .9f}, {r, s, z + .9f}, .09f, .09f, steel);
                legs.bar({s, -r, z + .9f}, {s, r, z + .9f}, .09f, .09f, steel);
                legs.bar({-r, s, z + (z > 2 ? 1.7f : -.7f)}, {r, s, z + .85f}, .05f, .05f, steel);
                legs.bar({s, -r, z + .85f}, {s, r, z + (z > 2 ? 1.7f : -.7f)}, .05f, .05f, steel);
            }
        // Butterfly valve and rotary feed below the cone.
        gear.as(hopper).flange({0, 0, bottom + .02f}, Z, .17f, zinc, black);
        gear.as(hopper).drum(.19f, .19f, bottom - .32f, bottom - .04f, blue, 24);
        gear.as(hopper).pipe({.18f, 0, bottom - .18f}, {.48f, 0, bottom - .18f}, .07f, motor, 16);

        // Pulse-jet collector with a rain hood, blow-down manifold and clean-air fan.
        auto f = gear.in(at(.45f, .35f, siloTop + .1f));
        f.drum(.42f, .42f, 0, .22f, bright, 40);
        f.drum(.5f, .5f, .22f, 1.28f, bright, 40);
        for (float z : {.24f, .75f, 1.24f}) f.drum(.525f, .525f, z, z + .04f, zinc, 40);
        for (int i = 0; i < 12; i++) f.in(turn(i * kTwoPi / 12)).box({.51f, 0, .75f}, {.02f, .035f, 1.f}, zinc);
        f.drum(.62f, .12f, 1.33f, 1.55f, bright, 40);
        f.drum(.62f, .62f, 1.3f, 1.335f, zinc, 40);
        f.pipe({-.4f, -.5f, .95f}, {.4f, -.5f, .95f}, .055f, blue, 16);
        for (int i = 0; i < 4; i++) f.pipe({-.3f + .2f * i, -.5f, .98f}, {-.3f + .2f * i, -.42f, 1.18f}, .02f, zinc, 10);
        f.box({.52f, 0, .7f}, {.1f, .34f, .5f}, blue, .012f);
        auto pop = gear.in(at(-.75f, -.45f, siloTop + .1f));
        pop.drum(.17f, .17f, 0, .28f, zinc, 24);
        pop.drum(.27f, .24f, .28f, .4f, red, 24);
        pop.drum(.03f, .03f, .4f, .56f, zinc, 10);
        gear.drum(.28f, .28f, siloTop + .3f, siloTop + .42f, zinc, 28);
        gear.drum(.33f, .32f, siloTop + .42f, siloTop + .46f, steel, 28);
        auto guard = group("Silo top guardrail", rails, home);
        constexpr int stanchions = 14;
        for (int i = 0; i < stanchions; i++) {
            float gate = (id ? 0.f : kPi) + .22f, sweep = (kTwoPi - .44f) / (stanchions - 1), a = gate + sweep * i, b = a + sweep;
            Vec3 p = polar(a, kSilo - .02f, siloTop), q = polar(b, kSilo - .02f, siloTop);
            guard.pipe(p, p + Z * 1.1f, .02f, yellow);
            if (i + 1 == stanchions) break;
            for (float z : {.55f, 1.1f}) guard.pipe(p + Z * z, q + Z * z, .02f, yellow);
            guard.bar(p + Z * .06f, q + Z * .06f, .006f, .1f, yellow);
        }
        guard.in(turn(id ? kHalfPi : -kHalfPi) * at(0, -kSilo, 0)).ladder(2.3f, siloTop + .02f, yellow);
        // Pneumatic fill line sweeps over the eave from a tanker coupling at chest height.
        float ang = id ? .75f : 2.2f;
        Vec3 d = polar(ang);
        auto line = group("Blower fill line", shell, home);
        line.elbowed({d * (kSilo + .17f) + Z * 1.05f, d * (kSilo + .17f) + Z * (siloTop + .85f), d * .55f + Z * (siloTop + .85f), d * .55f + Z * (siloTop + .15f)}, .057f, .5f, bright, 16);
        for (float z = kSiloBase; z < siloTop; z += 2) line.bar(d * kSilo + Z * z, d * (kSilo + .2f) + Z * z, .05f, .05f, zinc);
        line.pipe(d * (kSilo + .17f) + Z * 1.15f, d * (kSilo + .17f) + Z * .98f, .08f, red, 16);
        if (id == 1) {
            // Operator's mark on the barrel nearest the gate.
            auto text = group("Silo lettering", shell, home * turn(kPi + .12f) * at(0, -kSilo - .006f, siloTop - 2.6f));
            text.letter("CEMENT", .56f, blue, kSilo + .006f);
        } else
            group("Silo lettering", shell, home * turn(kPi - .3f) * at(0, -kSilo - .006f, siloTop - 2.6f)).letter("FLY ASH", .5f, blue, kSilo + .006f);
        // Screw feeder climbs from the valve to the cement scale.
        float dir = lane > silos[id] ? 1.f : -1.f;
        Vec3 from{0, .1f, bottom - .38f}, to{lane - silos[id] - dir * .55f, -.1f - siloY, 5.85f};
        auto screw = group("Screw feeder", hopper, home);
        screw.pipe(from - normalize(to - from) * .3f, to, .15f, steel, 24);
        for (int i = 1; i < 4; i++) {
            Vec3 c = lerp(from, to, i * .25f), u = normalize(to - from) * .03f;
            screw.pipe(c - u, c + u, .195f, zinc, 24);
        }
        screw.pipe(from - normalize(to - from) * .3f, from - normalize(to - from) * .72f, .13f, motor, 20);
        screw.pipe(to, to - Z * .55f, .12f, rubber, 20);
    }
    void coatAt(const Brush& b, Vec3 c, Vec3 size, const Tint& t) { coat(b, c, size, .13f, steel, t); }

    void tower() {
        Mat4 home = at(lane, 1, 0);
        auto a = group("Tower columns", frame, home);
        auto b = group("Tower secondary steel", frame, home);
        auto pads = group("Tower footings and wheel kerbs", footings, home);
        auto g = group("Tower guardrail", rails, home);
        auto h = group("Weigh hoppers", hopper, home);
        auto v = group("Gates and loading sock", hopper, home);
        Tint coat = dusty(grey({.2f, .215f, .215f}, .26f), .03f), tub = dusty(grey({.03f, .1f, .21f}, .19f), .05f);
        float w = 1.95f, d = 1.75f, roof = 10.7f;
        for (float u : {-w, w})
            for (float s : {-d, d}) {
                pads.box({u, s, -.05f}, {.7f, .7f, .8f}, block, .03f);
                for (float k : {-.12f, .12f}) coatAt(a, {u + k, s, roof / 2 + .17f}, {.02f, .25f, roof - .35f}, coat);
                coatAt(a, {u, s, roof / 2 + .17f}, {.23f, .014f, roof - .35f}, coat);
                b.box({u, s, .365f}, {.46f, .46f, .03f}, zinc);
                for (float k : {-.17f, .17f}) bolts->add(home * at(u + k, s - k, .38f) * Mat4::scale(1.6f));
                // Crash guards on the lane side.
                pads.pipe({u - std::copysign(.45f, u), s, -.3f}, {u - std::copysign(.45f, u), s, 1.05f}, .09f, yellow, 20);
                        for (float z : {.45f, .8f}) pads.pipe({u - std::copysign(.45f, u), s, z}, {u - std::copysign(.45f, u), s, z + .13f}, .093f, black, 20);
            }
        for (float z : {4.35f, kDeck - .14f, roof - .1f}) {
            for (float s : {-d, d}) b.wide({-w, s, z}, {w, s, z}, .26f, .14f, .01f, .014f, steel);
            for (float u : {-w, w}) b.wide({u, -d, z}, {u, d, z}, .26f, .14f, .01f, .014f, steel);
        }
        // Side bents are braced; the drive-through faces stay open to 4.2 m.
        for (float u : {-w, w}) {
            for (auto [lo, hi] : {std::pair{.7f, 4.2f}, {4.5f, kDeck - .3f}, {kDeck, roof - .2f}}) {
                b.bar({u, -d, lo}, {u, d, hi}, .06f, .06f, steel);
                b.bar({u, d, lo}, {u, -d, hi}, .06f, .06f, steel);
            }
        }
        for (float s : {-d, d}) {
            b.bar({-w, s, 4.5f}, {-.2f, s, kDeck - .3f}, .06f, .06f, steel);
            b.bar({w, s, 4.5f}, {.2f, s, kDeck - .3f}, .06f, .06f, steel);
            // Clearance bar over each lane mouth.
            float k = s > 0 ? 1.f : -1.f;
            v.box({0, s + k * .2f, 4.28f}, {3.3f, .025f, .3f}, yellow);
            v.in(at(0, s + k * .215f, 4.28f) * turn(k > 0 ? kPi : 0)).hazard(3.3f, .3f, black, .16f);
        }

        // Square aggregate hopper above, cement scale alongside, shared collecting cone.
        auto taper = [&](Vec3 top, Vec2 a0, Vec3 bottom, Vec2 a1, MaterialId mat, const Tint& t) {
            Mesh m;
            m.default_material = mat;
            m.default_part = hopper;
            m.double_sided = true;
            constexpr int rows = 10, cols = 12;
            std::array<Vec2, 4> corner{{{-1, -1}, {1, -1}, {1, 1}, {-1, 1}}};
            for (int f = 0; f < 4; f++) {
                Vec2 p = corner[f], q = corner[(f + 1) % 4];
                uint32_t base = m.positions.size();
                for (int j = 0; j <= rows; j++)
                    for (int i = 0; i <= cols; i++) {
                        float s = float(j) / rows, r = float(i) / cols;
                        Vec2 e = p + (q - p) * r, half = a1 + (a0 - a1) * s;
                        Vec3 c = lerp(bottom, top, s);
                        m.positions.push_back(c + Vec3{e.x * half.x, e.y * half.y, 0});
                        uint32_t k = base + j * (cols + 1) + i, l = k + cols + 1;
                        if (i < cols && j < rows) m.indices.insert(m.indices.end(), {k, k + 1, l + 1, k, l + 1, l});
                    }
            }
            geom_ops::compute_normals(m);
            geom_ops::append_mesh(*h.mesh, stain(m, home, t), home);
        };
        taper({0, .2f, kDeck + 1.25f}, {1.25f, 1.1f}, {0, .2f, kDeck + .2f}, {1.25f, 1.1f}, blue, tub);
        taper({0, .2f, kDeck + .2f}, {1.25f, 1.1f}, {0, .1f, 6.25f}, {.34f, .34f}, blue, tub);
        taper({0, .1f, 5.75f}, {.85f, .8f}, {0, 0, 4.75f}, {.26f, .26f}, blue, tub);
        taper({0, .1f, 6.25f}, {.85f, .8f}, {0, .1f, 5.75f}, {.85f, .8f}, blue, tub);
        for (float z : {kDeck + 1.24f, kDeck + .2f}) {
            for (float s : {-1.f, 1.f}) {
                v.box({0, .2f + s * 1.13f, z}, {2.62f, .07f, .07f}, steel);
                v.box({s * 1.28f, .2f, z}, {.07f, 2.32f, .07f}, steel);
            }
        }
        for (float s : {-.6f, 0.f, .6f})
            for (float k : {-1.f, 1.f}) v.box({s, .2f + k * 1.125f, kDeck + .72f}, {.05f, .05f, 1.f}, steel);
        v.box({0, .2f, kDeck + 1.f}, {2.46f, 2.16f, .02f}, dark);
        // Load cells hang the hoppers from the deck beams.
        for (float u : {-1.28f, 1.28f})
            for (float s : {-.7f, 1.1f}) {
                v.pipe({u, s, kDeck - .02f}, {u, s, kDeck + .18f}, .05f, bright, 16);
                v.box({u, s, kDeck}, {.18f, .18f, .03f}, zinc);
            }
        v.box({0, 0, 4.71f}, {.66f, .62f, .12f}, zinc);
        for (float s : {-1.f, 1.f}) {
            v.pipe({s * .3f, .1f, 4.75f}, {s * .95f, .1f, 5.3f}, .045f, motor, 14);
            v.pipe({s * .3f, .1f, 4.75f}, {s * .5f, .1f, 4.92f}, .02f, bright, 10);
        }
        // Accordion loading sock, stiffened by wire hoops.
        std::vector<Vec2> folds;
        for (int i = 0; i <= 24; i++) folds.push_back({(i % 2 ? .285f : .235f) + .0018f * i, 3.72f + .04f * i});
        Mesh sock = lathe(folds, 40, rubber, hopper);
        sock.double_sided = true;
        v.add(sock);
        // Admixture and water lines.
        v.elbowed({{1.5f, -1.5f, .9f}, {1.5f, -1.5f, 5.2f}, {.55f, -.3f, 5.2f}, {.35f, -.15f, 4.6f}}, .05f, .25f, blue, 14);
        v.elbowed({{1.7f, -1.5f, .9f}, {1.7f, -1.5f, 5.9f}, {.4f, -.4f, 6.05f}}, .022f, .2f, bright, 10);

        grating({lane - w - .75f, 1 - d - .1f, kDeck + .02f}, {lane - 1.3f, 1 + d + .1f, kDeck + .02f}, frame, zinc);
        grating({lane + 1.3f, 1 - d - .1f, kDeck + .02f}, {lane + w + .2f, 1 + d + .1f, kDeck + .02f}, frame, zinc);
        grating({lane - 1.3f, 1 + 1.32f, kDeck + .02f}, {lane + 1.3f, 1 + d + .1f, kDeck + .02f}, frame, zinc);
        for (float s : {-d - .1f, d + .1f}) b.box({-.3f, s, kDeck - .06f}, {2 * w + .95f, .05f, .16f}, steel);
        g.railing({{w + .2f, -d - .1f, kDeck}, {-w - .75f, -d - .1f, kDeck}, {-w - .75f, d + .1f, kDeck}, {w + .2f, d + .1f, kDeck}}, yellow);
        g.in(at(-w - .75f, .4f, 0) * turn(-kHalfPi)).ladder(.05f, kDeck, yellow);

        // Ribbed weather hood over the head pulley.
        Tint cover = dusty(grey({.36f, .37f, .37f}, .34f));
        Mesh sheet = geom_ops::make_corrugated_sheet(2 * w + .9f, 2 * d + 1.f, .018f, .2f, .002f, 23 * 8, 14, bright, crown);
        Mat4 lid = home * at(0, 0, roof + .17f) * Mat4::rotation_x(.07f);
        geom_ops::append_mesh(*h.mesh, stain(sheet, lid, cover), lid);
        for (float s : {-d - .1f, 0.f, d + .1f}) b.box({0, s, roof + .07f + .07f * s}, {2 * w + .5f, .07f, .1f}, steel);
        for (int s : {-1, 1}) {
            Mat4 side = home * at(s * (w + .13f), 0, 9.75f) * turn(s * kHalfPi) * Mat4::rotation_x(kHalfPi);
            if (s > 0) side = side * at(0, .3f, 0);
            Mesh wall = geom_ops::make_corrugated_sheet(2 * d + .2f, s > 0 ? 1.1f : 1.7f, .016f, .2f, .002f, 18 * 8, 14, bright, crown);
            geom_ops::append_mesh(*h.mesh, stain(wall, side, cover), side);
        }
        // Floodlight and traffic signal for the driver.
        for (float s : {-1.f, 1.f}) {
            auto l = b.in(at(s * w, d + .22f, 5.1f) * Mat4::rotation_x(.5f));
            l.box({}, {.36f, .1f, .28f}, motor, .012f);
            l.box({0, .053f, 0}, {.31f, .008f, .23f}, lens);
        }
        b.box({w, d + .22f, 3.35f}, {.22f, .16f, .52f}, black, .02f);
        b.pipe({w, d + .3f, 3.47f}, {w, d + .32f, 3.47f}, .075f, red, 20);
        b.pipe({w, d + .3f, 3.24f}, {w, d + .32f, 3.24f}, .075f, motor, 20);
    }

    void feeder() {
        // Troughed belt, Warren side frames, return idlers and a cleated head drum.
        Vec3 lo{tail, belt, 1.05f}, hi{lane + .5f, belt, kDeck + 2.05f};
        auto a = group("Conveyor truss", conveyor);
        auto r = group("Idlers and pulleys", conveyor);
        auto c = group("Conveyor walkway rail", rails);
        Vec3 u = normalize(hi - lo), v = Y, n = cross(u, v);
        if (n.z < 0) n = -n;
        float len = length(hi - lo);
        Mat4 base = Mat4::from_basis(u, cross(n, u), n, lo);
        auto f = a.in(base);
        auto q = r.in(base);
        Tint coat = dusty(grey({.03f, .1f, .21f}, .19f), .04f);
        for (float s : {-.46f, .46f}) {
            for (float z : {-.52f, -.08f}) this->coat(f, {len / 2, s, z}, {len, .055f, .085f}, .16f, blue, coat);
            int panels = int(len / .95f);
            auto web = group("Truss lacing", conveyor, base);
            for (int i = 0; i < panels; i++) {
                float x0 = i * len / panels, x1 = (i + 1) * len / panels;
                web.box({x0, s, -.3f}, {.045f, .045f, .4f}, blue);
                web.bar({x0, s, i % 2 ? -.5f : -.1f}, {x1, s, i % 2 ? -.1f : -.5f}, .04f, .04f, blue);
            }
        }
        Mesh band;
        band.default_material = loose;
        band.default_part = conveyor;
        constexpr int rows = 260, cols = 16;
        Rng noise(seed.child("load"));
        for (int j = 0; j <= rows; j++)
            for (int i = 0; i <= cols; i++) {
                float x = len * j / rows, y = .72f * (float(i) / cols - .5f);
                float trough = .13f * std::max(0.f, std::abs(y) - .12f) / .24f;
                float burden = std::max(0.f, .1f - trough * .62f - .3f * y * y) * smoothstep(.25f, .29f, .36f - std::abs(y) + .02f);
                Vec3 w = base.transform_point({x, y, 0});
                burden *= .75f + 1.1f * fbm(w * 2.6f, 3) + .5f * fbm(w * 17, 2);
                burden = std::max(0.f, burden);
                band.positions.push_back({x, y, .03f + trough + burden});
                Vec4 stone = gain(grey({.27f, .245f, .205f}, .29f), 1 + 1.1f * fbm(w * 21, 2));
                band.vertex_albedo.push_back(mix(grey({.035f, .033f, .031f}, .04f), stone, smoothstep(.004f, .022f, burden)));
                uint32_t k = j * (cols + 1) + i, l = k + cols + 1;
                if (i < cols && j < rows) band.indices.insert(band.indices.end(), {k, l, l + 1, k, l + 1, k + 1});
            }
        band.double_sided = true;
        geom_ops::compute_normals(band);
        Brush load = group("Loaded belt", conveyor, base);
        load.add(band);
        for (float x = .5f; x < len - .3f; x += 1.02f) {
            q.pipe({x, -.12f, -.045f}, {x, .12f, -.045f}, .05f, motor, 12);
            for (float s : {-1.f, 1.f}) {
                q.pipe({x, s * .13f, -.04f}, {x, s * .38f, .1f}, .05f, motor, 12);
                q.box({x, s * .42f, .02f}, {.05f, .03f, .22f}, zinc);
            }
            q.box({x, 0, -.1f}, {.06f, .9f, .035f}, zinc);
            if (int(x) % 3 == 0) q.pipe({x, -.44f, -.42f}, {x, .44f, -.42f}, .045f, motor, 12);
        }
        q.box({len / 2, 0, -.365f}, {len, .7f, .012f}, rubber);
        for (float x : {-.05f, len + .02f}) {
            q.pipe({x, -.42f, -.17f}, {x, .42f, -.17f}, .19f, rubber, 28);
            q.pipe({x, -.54f, -.17f}, {x, .54f, -.17f}, .035f, bright, 12);
            for (float s : {-.52f, .52f}) q.box({x, s, -.19f}, {.24f, .09f, .17f}, zinc, .012f);
        }
        q.box({len - .1f, .85f, -.17f}, {.44f, .34f, .36f}, motor, .02f);
        q.pipe({len - .3f, .82f, -.17f}, {len - .85f, .82f, -.17f}, .15f, motor, 22);
        // Curved belt covers over the upper run, one hatch lifted.
        Mesh hood;
        hood.default_material = bright;
        hood.default_part = conveyor;
        hood.double_sided = true;
        for (int j = 0; j <= 1; j++)
            for (int i = 0; i <= 18; i++) {
                Vec3 e = polar(kPi * i / 18);
                hood.positions.push_back({j * .98f, .46f * e.x, .02f + .42f * e.y});
                uint32_t k = j * 19 + i;
                if (i < 18 && !j) hood.indices.insert(hood.indices.end(), {k, k + 19, k + 20, k, k + 20, k + 1});
            }
        geom_ops::compute_normals(hood);
        Prototype ph;
        ph.name = "Belt cover";
        ph.meshes.push_back(hood);
        for (float x : {0.f, .97f})
            for (int i = 0; i < 9; i++) {
                Vec3 p = polar(kPi * i / 9), e = polar(kPi * (i + 1) / 9);
                Brush{&ph.meshes.emplace_back(), conveyor}.bar({x, .47f * p.x, .02f + .43f * p.y}, {x, .47f * e.x, .02f + .43f * e.y}, .035f, .012f, zinc);
            }
        auto& covers = repeated(std::move(ph));
        int count = int(len) - 1;
        for (int i = 4; i < count; i++) {
            Rng k(seed.child("cover", i));
            float tone = k.range(.8f, 1.12f);
            if (i == 7 || k.chance(.7f * env.wind_damage)) continue;
            covers.add(base * at(float(i), 0, 0), toned(tone, .2f));
        }
        // Walkway on the near side.
        grating({0.2f, .5f, -.14f}, {len - 1.4f, 1.12f, -.14f}, conveyor, zinc, base);
        for (float x = .4f; x < len - 1.4f; x += 1.6f) q.box({x, .8f, -.2f}, {.05f, .64f, .06f}, zinc);
        Vec3 p0 = base.transform_point({.2f, 1.12f, -.14f}), p1 = base.transform_point({len - 1.4f, 1.12f, -.14f});
        c.railing({p0, p1}, yellow);
        // Trestles.
        for (float x : {.27f, .56f}) {
            Vec3 t = base.transform_point({len * x, 0, -.56f});
            for (float s : {-1.f, 1.f}) {
                r.bar({t.x, belt + s * .46f, t.z}, {t.x, belt + s * .95f, .2f}, .12f, .12f, steel);
                r.box({t.x, belt + s * .95f, .0f}, {.5f, .5f, .6f}, block, .02f);
            }
            for (float z = .9f; z + .8f < t.z; z += 1.3f) {
                float w0 = lerpf(.95f, .46f, z / t.z), w1 = lerpf(.95f, .46f, std::min(1.f, (z + 1.3f) / t.z));
                r.bar({t.x, belt - w0, z}, {t.x, belt + w0, z}, .07f, .07f, steel);
                r.bar({t.x, belt - w0, z}, {t.x, belt + w1, std::min(t.z, z + 1.3f)}, .05f, .05f, steel);
            }
        }
        r.wide({lo.x - .3f, belt, .28f}, {lo.x - .3f, belt, .7f}, .3f, .5f, .02f, .02f, steel);
    }

    void aggregates() {
        // Interlocking precast blocks, 1.5 x 0.75 x 0.75 m, laid in running bond.
        Prototype p;
        p.name = "Interlocking block";
        Mesh cube = geom_ops::make_beveled_box({.744f, .37f, .37f}, .03f, block, bins);
        Mesh body = plate_box({1.42f, .742f, .68f}, {14, 7, 7}, block, bins);
        Tint t = [&](Vec3 q, Vec3 n) {
            Vec4 c = gain(grey({.265f, .25f, .22f}, .28f), 1 + .4f * fbm(q * 2.4f, 4) + .2f * fbm(q * 13, 2));
            return mix(c, grey({.12f, .11f, .09f}, .15f), saturate(wear * (.2f + 1.3f * streaks(q, .12f, .8f)) * (n.z > .7f ? 1.3f : 1.f)));
        };
        Mesh both = stain(cube, {}, t);
        geom_ops::append_mesh(both, stain(body, {}, t));
        p.meshes.push_back(std::move(both));
        Mesh knobs;
        for (float x : {-.375f, .375f})
            geom_ops::append_mesh(knobs, geom_ops::make_cylinder(.15f, .11f, .07f, 20, 1, block, bins), at(x, 0, .37f));
        p.meshes.push_back(stain(knobs, {}, t));
        auto& wall = repeated(std::move(p));
        auto lay = [&](Vec3 a, Vec3 dir, float len, int rows, Seed key, float thick = 1) {
            for (int j = 0; j < rows; j++) {
                float start = j % 2 ? .75f : 0;
                for (float s = start; s + 1.4f < len + .1f; s += 1.5f) {
                    Rng r(key.child(j).child(uint64_t(s * 10)));
                    float jog = r.normal(0, .012f), yaw = r.normal(0, .008f);
                    Vec3 c = a + dir * (s + .75f) + cross(Z, dir) * jog + Z * (.37f + .742f * j - .08f);
                    wall.add(Mat4::translation(c) * turn(std::atan2(dir.y, dir.x) + yaw) * Mat4::scale({1, thick, 1}), toned(r.range(.8f, 1.15f)));
                }
                // Half blocks close alternate courses.
                if (j % 2)
                    for (float e : {.375f, len - .375f})
                        wall.add(Mat4::translation(a + dir * e + Z * (.29f + .742f * j)) * turn(std::atan2(dir.y, dir.x)) * Mat4::scale({.5f, thick, 1}), toned(1));
            }
        };
        float x0 = 2.75f, back = -hy + .38f, step = 2.15f;
        lay({x0 - .37f, back, 0}, X, 7.5f, 3, seed.child("rear"));
        for (int i = 0; i < 4; i++) lay({x0 + i * step, back + .38f, 0}, Y, 3.f, 3, seed.child("divider", i), .62f);
        // Drained heaps lean on the push walls at about 34 degrees.
        std::array<Vec4, 3> tones{grey({.36f, .33f, .28f}, .38f), grey({.44f, .32f, .18f}, .46f), grey({.2f, .2f, .205f}, .22f)};
        std::array<float, 3> grain{.024f, .004f, .038f};
        for (int i = 0; i < 3; i++) {
            float left = x0 + i * step + .22f, width = step - .44f;
            surface("Aggregate heap", heaps, loose, {left, back + .36f}, {left + width, back + 4.6f}, .05f, [&](Vec2 q, Vec4& c, float& wet) {
                Vec3 w{q.x, q.y, 3.f * i};
                float away = q.y - back - .7f, across = std::abs(q.x - left - width / 2);
                float h = 2.f - .1f * i - .67f * std::hypot(std::max(0.f, away), .5f * across) + .22f * fbm(w * .9f, 3);
                h = std::min(h, 1.95f) + grain[i] * 1.6f * fbm(w * (i == 1 ? 9.f : 17.f), 3);
                c = gain(tones[i], 1 + .3f * fbm(w * 1.3f, 3) + (i == 1 ? .15f : .9f) * fbm(w * 23, 2));
                c = gain(c, 1 - .3f * smoothstep(.6f, 1.6f, h) * (i == 1));
                wet = i == 1 ? .25f * smoothstep(1.2f, .3f, h) : 0;
                return std::max(h, -.12f);
            });
            // Coarse stones roll out to the toe.
            for (int k = 0; k < (i == 1 ? 60 : 700); k++) {
                Rng r(seed.child("roll", i).child(k));
                float u = left + r.uniform() * width, reach = r.range(.4f, 3.9f), size = grain[i] * r.range(.7f, 1.5f) + .006f;
                float h = 2.f - .1f * i - .67f * std::hypot(std::max(0.f, reach - .34f), .5f * std::abs(u - left - width / 2));
                stone(r, {u, back + .36f + reach, std::max(.02f, h + .02f)}, size, i == 2 ? .6f : 1);
            }
        }
        auto sign = group("Bay markers", bins);
        for (int i = 0; i < 3; i++) {
            auto s = sign.in(at(x0 + (i + .5f) * step, back + .385f, 2.35f) * turn(kPi));
            s.box({0, .02f, 0}, {.6f, .02f, .36f}, white);
            s.in(at(0, .004f, -.11f)).letter(i == 0 ? "20" : i == 1 ? "0-4" : "10", .22f, black);
        }
        // Receiving hopper over the conveyor tail, screened by a grizzly.
        auto h = group("Receiving hopper", bins, at(tail - .15f, belt, 0));
        for (float s : {-1.f, 1.f}) {
            h.in(at(0, s * .98f, 1.72f) * Mat4::rotation_x(s * -.75f)).box({}, {2.1f, .035f, 1.25f}, blue);
            h.in(at(s * 1.f, 0, 1.72f) * Mat4::rotation_y(s * .55f)).box({}, {.035f, 2.f, 1.2f}, blue);
            for (float k : {-1.f, 1.f}) h.box({s * .98f, k * 1.25f, 1.f}, {.12f, .12f, 2.2f}, steel);
            h.box({0, s * 1.37f, 2.16f}, {2.6f, .08f, .12f}, yellow);
            h.box({s * 1.28f, 0, 2.16f}, {.08f, 2.7f, .12f}, yellow);
        }
        for (int i = -6; i <= 6; i++) h.box({i * .19f, 0, 2.12f}, {.022f, 2.66f, .09f}, zinc);
        auto fill = group("Hopper charge", heaps, at(tail - .15f, belt, 0));
        Mesh mound = geom_ops::make_displaced_rock(seed.child("charge"), {1.05f, 1.05f, .42f}, RockOptions{4, 0, 0, .05f, .03f, 0, loose, heaps});
        fill.add(mound, at(0, 0, 1.66f));
    }

    void control() {
        // Site office on sleepers, facing the lane.
        auto a = group("Control cabin", cabin, at(-7.35f, 3.35f, 0));
        auto g = group("Cabin glazing", glass, at(-7.35f, 3.35f, 0));
        Tint coat = dusty(grey({.5f, .5f, .455f}, .5f));
        float w = 3.f, d = 2.1f, h = 2.5f, z = .3f;
        for (float u : {-1.1f, 1.1f}) a.as(footings).box({u, 0, .08f}, {.3f, d + .1f, .5f}, block, .015f);
        Mat4 base = a.frame;
        auto wall = group("Cabin cladding", cabin, base);
        for (int s : {-1, 1}) {
            for (auto [span, off, yaw] : {std::array{w, d / 2, s > 0 ? kPi : 0.f}, std::array{d, w / 2, s * kHalfPi}}) {
                Mat4 xf = base * turn(yaw) * at(0, -off, z + h / 2) * Mat4::rotation_x(kHalfPi);
                Mesh m = geom_ops::make_corrugated_sheet(span, h, .011f, .15f, 0, int(span / .15f) * 8, 26, enamel, cabin);
                geom_ops::append_mesh(*wall.mesh, stain(m, xf, coat), xf);
            }
        }
        a.box({0, 0, z + h / 2}, {w - .04f, d - .04f, h - .04f}, dark);
        for (float u : {-w / 2, w / 2})
            for (float v : {-d / 2, d / 2}) a.box({u, v, z + h / 2}, {.09f, .09f, h}, blue, .008f);
        for (float t : {z, z + h}) {
            for (float v : {-d / 2, d / 2}) a.box({0, v, t}, {w + .08f, .1f, .14f}, blue, .008f);
            for (float u : {-w / 2, w / 2}) a.box({u, 0, t}, {.1f, d + .08f, .14f}, blue, .008f);
        }
        this->coat(wall, {0, 0, z + h + .06f}, {w + .3f, d + .3f, .06f}, .1f, enamel, coat);
        auto window = [&](Brush b, Brush gl, float x, float wide) {
            b.box({x, .0f, z + 1.55f}, {wide, .02f, .95f}, dark);
            gl.box({x, -.022f, z + 1.55f}, {wide - .06f, .006f, .89f}, pane);
            for (float s : {-1.f, 1.f}) {
                b.box({x + s * wide / 2, -.02f, z + 1.55f}, {.055f, .06f, 1.f}, white, .006f);
                b.box({x, -.02f, z + 1.55f + s * .475f}, {wide + .055f, .06f, .055f}, white, .006f);
            }
            b.box({x, -.025f, z + 1.55f}, {.035f, .04f, .92f}, white);
        };
        Mat4 front = turn(kPi) * at(0, -d / 2 - .012f, 0), side = turn(kHalfPi) * at(0, -w / 2 - .012f, 0);
        window(a.in(front), g.in(front), -.62f, 1.25f);
        window(a.in(side), g.in(side), 0, 1.4f);
        auto door = a.in(front * at(.85f, 0, 0));
        door.box({0, -.01f, z + 1.05f}, {.86f, .04f, 2.05f}, blue, .008f);
        door.box({0, -.035f, z + 1.5f}, {.4f, .01f, .5f}, dark);
        door.box({-.34f, -.05f, z + 1.f}, {.12f, .05f, .03f}, bright);
        door.box({0, -.4f, .16f}, {1.f, .7f, .28f}, block, .015f);
        auto ac = a.in(turn(kPi) * at(-1.1f, -d / 2 - .22f, z + 2.12f));
        ac.box({}, {.62f, .4f, .44f}, white, .02f);
        ac.pipe({.06f, -.2f, 0}, {.06f, -.206f, 0}, .17f, black, 24);
        a.pipe({-1.3f, -.8f, z + h}, {-1.3f, -.8f, z + h + 2.2f}, .016f, zinc);
        // Admixture totes on a drip tray behind the cabin.
        auto t = group("Admixture totes", hopper, at(-7.4f, .85f, 0));
        for (int i = 0; i < 2; i++) {
            auto c = t.in(at(-.62f + 1.22f * i, 0, 0));
            c.box({0, 0, .07f}, {1.1f, 1.f, .14f}, black, .01f);
            c.box({0, 0, .64f}, {1.04f, .94f, .96f}, white, .06f);
            c.drum(.1f, .1f, 1.1f, 1.17f, i ? red : blue, 18);
            for (float z1 : {.25f, .5f, .75f, 1.f}) {
                for (float s : {-1.f, 1.f}) {
                    c.pipe({-.55f, s * .5f, z1}, {.55f, s * .5f, z1}, .01f, zinc, 6);
                    c.pipe({s * .55f, -.5f, z1}, {s * .55f, .5f, z1}, .01f, zinc, 6);
                }
            }
            for (int k = 0; k < 6; k++)
                for (float s : {-1.f, 1.f}) c.pipe({-.55f + .22f * k, s * .5f, .14f}, {-.55f + .22f * k, s * .5f, 1.12f}, .01f, zinc, 6);
        }
    }

    void mixer() {
        // Three-axle transit mixer backed under the sock, cab toward the gate.
        Mat4 home = at(lane, 1.05f, 0);
        auto a = group("Mixer chassis", truck, home);
        auto d = group("Mixer drum", truck, home);
        auto w = group("Mixer wheels", tires, home);
        auto g = group("Mixer glazing", glass, home);
        for (float s : {-.42f, .42f}) a.box({s, 2.75f, .98f}, {.09f, 8.1f, .26f}, black);
        for (float y : {-.9f, .8f, 2.6f, 4.4f, 6.4f}) a.box({0, y, .98f}, {.8f, .1f, .18f}, black);
        auto wheel = [&](float x, float y, bool dual) {
            float sx = x > 0 ? 1.f : -1.f;
            for (int k = 0; k < (dual ? 2 : 1); k++) {
                float c = x - sx * .32f * k, r = .52f, h = .135f;
                auto t = w.in(at(c, y, r - .012f) * Mat4::rotation_y(sx * kHalfPi));
                t.add(lathe({{.3f, -h}, {.4f, -h - .008f}, {.485f, -h + .012f}, {r, -h + .045f}, {r, h - .045f}, {.485f, h - .012f}, {.4f, h + .008f}, {.3f, h}}, 44, rubber, tires));
                for (int i = 0; i < 40; i++)
                    for (float q : {-.06f, .06f}) t.in(turn(i * kTwoPi / 40 + (q > 0 ? .08f : 0))).box({r, 0, q}, {.022f, .046f, .085f}, rubber);
                t.add(lathe({{.301f, -h}, {.301f, h - .02f}, {.27f, h - .015f}, {.255f, k || !dual ? .06f : -.02f}, {.12f, k || !dual ? .075f : -.04f}, {.11f, h - .01f}, {.001f, h}}, 36, rim, tires));
                for (int i = 0; i < 10; i++) t.pipe(polar(i * kTwoPi / 10, .165f, .03f), polar(i * kTwoPi / 10, .165f, .1f), .015f, rim, 6);
            }
        };
        for (float s : {-1.f, 1.f}) {
            wheel(s * 1.03f, 5.55f, false);
            for (float y : {.45f, 1.8f}) wheel(s * 1.08f, y, true);
            // Fenders, fuel tank, water tank and steps.
            for (int i = 0; i < 9; i++) {
                Vec3 p = polar(kPi * (.08f + .84f * i / 9), .64f), q = polar(kPi * (.08f + .84f * (i + 1) / 9), .64f);
                a.bar({s * 1.03f, 5.55f + p.x, .5f + p.y}, {s * 1.03f, 5.55f + q.x, .5f + q.y}, .34f, .02f, white);
            }
            a.box({s * .95f, 1.12f, 1.2f}, {.62f, 2.6f, .03f}, black);
            a.box({s * .95f, -.24f, .95f}, {.62f, .02f, .5f}, rubber);
        }
        for (float y : {.45f, 1.8f, 5.55f}) a.pipe({-1.f, y, .52f}, {1.f, y, .52f}, .085f, black, 14);
        a.pipe({.86f, 2.95f, .82f}, {.86f, 4.35f, .82f}, .29f, rim, 28);
        a.pipe({-.86f, 2.95f, .82f}, {-.86f, 3.9f, .82f}, .26f, rim, 28);
        a.pipe({-.8f, 3.95f, 1.72f}, {.8f, 3.95f, 1.72f}, .27f, white, 28);

        // Cab: a crowned shell with raked screen, set over the front axle.
        std::vector<Vec2> side{{4.62f, .86f}, {6.72f, .8f}, {6.8f, 1.35f}, {6.72f, 1.78f}, {6.42f, 2.72f}, {6.24f, 2.9f}, {4.7f, 2.92f}, {4.62f, 2.76f}};
        for (int k = 0; k < 3; k++) {
            // Corner cutting rounds the folded panels without softening the flats.
            std::vector<Vec2> cut;
            for (size_t i = 0; i < side.size(); i++) {
                Vec2 p = side[i], q = side[(i + 1) % side.size()];
                float t = std::min(.25f, .1f / length(q - p));
                cut.push_back(p + (q - p) * t);
                cut.push_back(q + (p - q) * t);
            }
            side = std::move(cut);
        }
        Mesh shell;
        shell.default_material = white;
        shell.default_part = truck;
        shell.double_sided = true;
        Vec2 heart{5.7f, 1.85f};
        uint32_t n = side.size();
        constexpr std::array<Vec2, 8> hoops{{{-1.14f, .96f}, {-1.125f, .985f}, {-1.08f, 1}, {-.4f, 1.004f}, {.4f, 1.004f}, {1.08f, 1}, {1.125f, .985f}, {1.14f, .96f}}};
        for (auto hoop : hoops)
            for (Vec2 p : side) {
                Vec2 e = heart + (p - heart) * hoop.y;
                shell.positions.push_back({hoop.x * (1 - .05f * smoothstep(1.7f, 2.9f, e.y)), e.x, e.y});
            }
        for (uint32_t h = 0; h + 1 < hoops.size(); h++)
            for (uint32_t i = 0; i < n; i++) {
                uint32_t k = h * n + i, l = h * n + (i + 1) % n;
                shell.indices.insert(shell.indices.end(), {k, k + n, l + n, k, l + n, l});
            }
        for (uint32_t end : {0u, uint32_t(hoops.size() - 1) * n})
            for (uint32_t i = 1; i + 1 < n; i++) {
                if (end) shell.indices.insert(shell.indices.end(), {end, end + i, end + i + 1});
                else shell.indices.insert(shell.indices.end(), {end, end + i + 1, end + i});
            }
        geom_ops::compute_normals(shell);
        a.add(shell);
        // Contrast skirt, visor and roof deflector.
        for (float s : {-1.f, 1.f}) a.box({s * 1.142f, 5.56f, 1.42f}, {.012f, 1.95f, .22f}, blue, .004f);
        a.in(at(0, 6.52f, 2.83f) * Mat4::rotation_x(-.5f)).box({}, {1.9f, .3f, .035f}, black, .01f);
        a.in(at(0, 5.1f, 3.07f) * Mat4::rotation_x(-.38f)).box({}, {1.7f, .8f, .05f}, white, .02f);
        a.box({0, 6.8f, 1.62f}, {.7f, .02f, .1f}, blue, .005f);
        auto windscreen = a.in(at(0, 6.575f, 2.24f) * turn(kPi) * Mat4::rotation_x(-.288f));
        windscreen.box({0, -.006f, 0}, {1.92f, .02f, .86f}, black, .008f);
        g.in(at(0, 6.575f, 2.24f) * turn(kPi) * Mat4::rotation_x(-.288f)).box({0, -.02f, 0}, {1.84f, .006f, .78f}, pane);
        for (float s : {-1.f, 1.f}) {
            auto dr = a.in(turn(s * kHalfPi) * at(0, 0, 0));
            float o = -1.1f;
            dr.in(at(s * 5.55f, o, 2.2f) * Mat4::rotation_x(-.075f)).box({0, 0, 0}, {.98f, .02f, .7f}, black, .008f);
            g.in(turn(s * kHalfPi) * at(s * 5.55f, o - .012f, 2.2f) * Mat4::rotation_x(-.075f)).box({}, {.9f, .006f, .62f}, pane);
            for (float e : {4.98f, 6.13f}) dr.box({s * e, -1.128f, 1.62f}, {.012f, .02f, 1.5f}, black);
            dr.box({s * 5.1f, -1.15f, 1.55f}, {.17f, .03f, .035f}, black);
            a.box({s * .82f, 6.79f, 1.12f}, {.4f, .03f, .2f}, lens, .012f);
            a.box({s * 1.07f, 6.77f, 1.12f}, {.1f, .05f, .2f}, amber, .01f);
            a.box({s * 1.34f, 6.45f, 2.2f}, {.2f, .07f, .46f}, black, .02f);
            a.bar({s * 1.06f, 6.45f, 2.5f}, {s * 1.34f, 6.45f, 2.42f}, .03f, .03f, black);
            a.box({s * 1.08f, 4.95f, .62f}, {.3f, .5f, .05f}, black);
            a.pipe({s * .6f, 5.4f, 2.87f}, {s * .6f, 5.4f, 2.98f}, .08f, amber, 16);
        }
        for (int i = 0; i < 6; i++) a.box({0, 6.78f, 1.3f + .075f * i}, {1.3f, .03f, .035f}, black);
        a.box({0, 6.82f, .72f}, {2.3f, .2f, .3f}, black, .03f);
        a.box({0, 6.93f, .74f}, {.5f, .012f, .12f}, white);
        a.pipe({-.72f, 4.45f, 1.1f}, {-.72f, 4.45f, 3.2f}, .07f, rim, 18);

        // Drum axis rises toward the charge hopper at the tail.
        Vec3 nose{0, 4.35f, 1.78f}, mouth{0, -.62f, 3.02f};
        Vec3 axis = normalize(mouth - nose);
        float len = length(mouth - nose);
        Mat4 spin = Mat4::from_basis(X, cross(axis, X), axis, nose);
        std::vector<Vec2> bowl;
        for (int i = 0; i <= 120; i++) {
            float t = i / 120.f, r;
            if (t < .3f) r = .52f + .63f * std::sin(t / .3f * kHalfPi);
            else if (t < .55f) r = 1.15f;
            else r = lerpf(1.15f, .5f, std::pow((t - .55f) / .45f, 1.15f));
            bowl.push_back({r, t * len});
        }
        Mesh drum = lathe(bowl, 176, white, truck);
        Mat4 world = home * spin;
        auto livery = group("Mixer drum shell", truck, world);
        geom_ops::append_mesh(*livery.mesh, stain(drum, world, [&](Vec3 p, Vec3 n) {
            Vec3 q = p - world.transform_point({});
            float x = dot(q, X), z = dot(q, normalize(home.transform_vector(axis))), y = dot(q, cross(axis, X));
            float phase = std::atan2(y, x) / kTwoPi + z / 2.6f;
            float band = std::abs(phase - std::round(phase));
            Vec4 c = mix(grey({.6f, .6f, .57f}, .6f), grey({.035f, .13f, .26f}, .22f), smoothstep(.112f, .1f, band));
            float crust = .1f + .7f * smoothstep(len - 1.7f, len, z) + .9f * fbm(p * 1.6f, 4) + .3f * fbm(p * 9, 2);
            c = mix(c, gain(cement, .85f), saturate(wear * crust));
            return n.z > .6f ? mix(c, cement, .3f * wear) : c;
        }), world);
        auto roll = d.in(spin);
        roll.add(lathe({{1.1f, len * .69f}, {1.12f, len * .69f}, {1.12f, len * .71f}, {1.06f, len * .71f}}, 72, rim, truck));
        roll.drum(.3f, .3f, -.35f, .02f, motor, 28);
        d.box({0, 4.55f, 1.55f}, {.8f, .5f, .9f}, black, .03f);
        for (float s : {-1.f, 1.f}) {
            d.bar({s * .5f, .85f, 1.1f}, {s * .62f, .62f, 2.05f}, .1f, .16f, black);
            d.bar({s * .5f, -.25f, 1.1f}, {s * .62f, .62f, 2.05f}, .08f, .1f, black);
            d.pipe({s * .62f, .5f, 2.f}, {s * .62f, .72f, 1.95f}, .12f, rim, 18);
            d.bar({s * .42f, -1.05f, 1.1f}, {s * .4f, -.95f, 3.05f}, .07f, .09f, black);
        }
        d.box({0, -1.05f, 1.02f}, {2.2f, .12f, .22f}, black);
        for (float s : {-1.f, 1.f}) d.box({s * .85f, -1.12f, 1.02f}, {.32f, .02f, .12f}, red);
        // Charge funnel, collector and swivel chute.
        Mesh funnel = lathe({{.26f, 3.f}, {.3f, 3.2f}, {.56f, 3.55f}, {.6f, 3.56f}, {.33f, 3.18f}}, 32, white, truck);
        funnel.double_sided = true;
        d.add(funnel, at(0, -.78f, 0));
        d.add(lathe({{.2f, 1.9f}, {.46f, 2.5f}, {.48f, 2.5f}, {.23f, 1.9f}}, 28, white, truck), at(0, -1.15f, 0));
        Mesh chute;
        chute.default_material = rim;
        chute.default_part = truck;
        chute.double_sided = true;
        for (int j = 0; j <= 1; j++)
            for (int i = 0; i <= 12; i++) {
                Vec3 e = polar(kPi * (1 + i / 12.f));
                chute.positions.push_back({1.25f * j, .2f * e.x, .2f * e.y});
                uint32_t k = j * 13 + i;
                if (i < 12 && !j) chute.indices.insert(chute.indices.end(), {k, k + 13, k + 14, k, k + 14, k + 1});
            }
        geom_ops::compute_normals(chute);
        d.add(chute, at(0, -1.2f, 1.9f) * turn(-.55f) * Mat4::rotation_y(.42f));
        // Rear platform ladder.
        for (float s : {.95f, 1.25f}) d.pipe({s, -.9f, .7f}, {s, -.75f, 3.f}, .018f, rim);
        for (int i = 0; i < 8; i++) d.pipe({.95f, -.89f + .018f * i, .85f + .28f * i}, {1.25f, -.89f + .018f * i, .85f + .28f * i}, .014f, rim, 6);
    }

    void ground() {
        Vec2 lo{-hx - 1.2f, -hy - 1.5f}, hi{hx + 1.6f, hy + 3.7f};
        surface("Batch yard slab", yard, paving, lo, hi, .095f, [&](Vec2 p, Vec4& c, float& wet) {
            Vec3 q{p.x, p.y, 0};
            float broad = fbm(q * .4f, 4), fine = fbm(q * 4.6f, 3);
            c = gain(grey({.235f, .224f, .2f}, .255f), 1 + .28f * broad + .2f * fine);
            float jx = std::abs(p.x / 4 - std::round(p.x / 4)) * 4, jy = std::abs(p.y / 4 - std::round(p.y / 4)) * 4;
            float joint = smoothstep(.06f, .02f, std::min(jx, jy));
            // Spilled cement whitens the lane; washout darkens it again where trucks stop.
            float off = p.x - lane;
            float bloom = std::exp(-.12f * off * off) * smoothstep(6.5f, .5f, std::abs(p.y - .4f) + 1.2f * broad);
            c = mix(c, grey({.41f, .395f, .355f}, .43f), saturate(wear * (.95f * bloom + .35f * smoothstep(-.1f, .4f, broad))));
            float track = smoothstep(.32f, .1f, std::abs(std::abs(off + .1f * std::sin(p.y * .7f)) - 1.03f) + .16f * fine);
            c = gain(c, 1 - .4f * wear * track);
            float pool = length(Vec2{off - .2f, (p.y + .4f) * .75f}) / 1.5f + .9f * broad + .3f * fine;
            float rinse = std::max(smoothstep(1.f, .55f, pool), .9f * smoothstep(.36f, .14f, std::abs(off - .5f - .25f * std::sin(1.3f * p.y)) + .25f * fine) * smoothstep(.5f, -1, p.y));
            wet = saturate(rinse * (.45f + 1.1f * env.moisture));
            c = mix(c, grey({.12f, .114f, .102f}, .13f), .65f * wet);
            // Fines track out of the bays.
            float sand = smoothstep(1.5f, 0, std::max(std::max(2.2f - p.x, p.x - 9.6f), p.y - .2f) + .9f * broad + .5f * fine);
            c = mix(c, gain(grey({.27f, .225f, .16f}, .3f), 1 + .4f * fine), .75f * sand);
            c = gain(c, 1 - .42f * joint * (1 - sand));
            float d = verge(p, lo, hi, 1.4f);
            c = margin(c, p, d);
            return feather(d) - .005f * joint - .012f * rinse + .012f * sand * fine;
        });
        for (int i = 0; i < 6000; i++) {
            Rng r(seed.child("chip", i));
            float u = r.range(lo.x, hi.x), v = r.range(lo.y, hi.y), size = .007f + .026f * std::pow(r.uniform(), 3.f);
            float d = verge({u, v}, lo, hi, 1.4f);
            bool bay = u > 2 && v < 2.4f;
            if (d < 0 || std::abs(u - lane) < 1.6f || !r.chance(d < 1.3f || bay ? .9f : .12f)) continue;
            stone(r, {u, v, .012f}, size, 1.1f);
        }
        for (int i = 0; i < 380; i++) {
            Rng r(seed.child("weed_site", i));
            float t = r.uniform() * 2 - 1, k = r.chance(.5f) ? 1.f : -1.f, off = r.range(-.2f, .7f), size = r.range(.35f, 1.f);
            Vec3 p = i % 2 ? Vec3{t * (hx + 1), k > 0 ? hi.y - .9f + off : lo.y + .9f - off, 0} : Vec3{k > 0 ? hi.x - .9f + off : lo.x + .9f - off, t * (hy + 2) + 1, 0};
            if (std::abs(p.x - lane) < 1.9f || !r.chance(.45f + 1.2f * gradient_noise(p * .7f))) continue;
            weed(r, p, size);
        }
        auto post = group("Lane bollards", footings);
        for (float y : {6.6f, 4.6f})
            for (float s : {-1.9f, 1.9f}) {
                post.pipe({lane + s, y, -.3f}, {lane + s, y, 1.f}, .085f, yellow, 20);
                post.pipe({lane + s, y, .66f}, {lane + s, y, .8f}, .088f, black, 20);
            }
        grade(lo - Vec2(.4f), hi + Vec2(.4f), -.05f, 10, 6.6f);
    }

    void build() {
        Prototype p;
        p.name = "Hex bolt";
        Brush b{&p.meshes.emplace_back(), frame};
        b.drum(.02f, .02f, 0, .005f, zinc, 10);
        b.drum(.016f, .015f, .005f, .022f, zinc, 6);
        bolts = &repeated(std::move(p));
        aggregate(heaps);
        sprouts(grass);
        for (int i = 0; i < 2; i++) cement_silo(i);
        tower();
        feeder();
        aggregates();
        control();
        if (truckHere) mixer();
        ground();
        deliver(248000);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "concrete_batching_plant";
    out.category = "structure.industrial";
    BatchPlant(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("concrete_batching_plant", "structure.industrial",
                    "Ready-mix concrete plant with twin cement silos, inclined belt, weigh tower and aggregate bays",
                    generate)
