#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <list>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Path = std::vector<Vec3>;
using Profile = std::vector<Vec2>;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

Mat4 at(Vec3 p) {
    return Mat4::translation(p);
}
Vec3 radial(float a, float r = 1, float z = 0) {
    return {r * std::cos(a), r * std::sin(a), z};
}
// Local +Z leaves the surface and local +Y follows the up hint.
Mat4 facing(Vec3 p, Vec3 normal, Vec3 up = Z) {
    Vec3 n = normalize(normal), x = normalize(cross(up, n));
    return Mat4::from_basis(x, cross(n, x), n, p);
}
Mat4 axial(Vec3 p, Vec3 dir) {
    auto f = Basis::from_normal(dir);
    return Mat4::from_basis(f.tangent, f.bitangent, f.normal, p);
}

// Surface of revolution about Z from an (r, z) section drawn bottom to top.
// Folds sharper than the crease keep separate normals on either side.
Mesh revolve(const Profile& s, int n, MaterialId mat, PartId part) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    auto normal = [&](size_t i) {
        Vec2 d = s[i + 1] - s[i];
        float l = std::max(1e-7f, length(d));
        return Vec2{d.y / l, -d.x / l};
    };
    float arc = 0;
    for (size_t i = 0; i + 1 < s.size(); i++) {
        Vec2 here = normal(i);
        std::array<Vec2, 2> soft{here, here};
        if (i && dot(normal(i - 1), here) > .8f) soft[0] += normal(i - 1);
        if (i + 2 < s.size() && dot(normal(i + 1), here) > .8f) soft[1] += normal(i + 1);
        uint32_t base = m.positions.size();
        for (int k = 0; k < 2; k++) {
            Vec2 p = s[i + k];
            for (int j = 0; j <= n; j++) {
                float a = kTwoPi * (j % n) / n;
                m.positions.push_back(radial(a, p.x, p.y));
                m.normals.push_back(normalize(radial(a, soft[k].x, soft[k].y)));
                m.uvs.push_back({kTwoPi * j / n * std::max(.01f, p.x), arc});
            }
            if (!k) arc += length(s[i + 1] - s[i]);
        }
        for (uint32_t j = 0; j < uint32_t(n); j++) {
            uint32_t a = base + j, b = a + 1, d = a + n + 1, c = d + 1;
            if (s[i].x > 1e-5f) m.indices.insert(m.indices.end(), {a, b, c});
            if (s[i + 1].x > 1e-5f) m.indices.insert(m.indices.end(), {a, c, d});
        }
    }
    geom_ops::compute_tangents(m);
    geom_ops::ensure_attrs(m);
    return m;
}

// Replace each interior corner by a circular arc of the given bend radius.
Path fillet(const Path& p, float bend, int steps = 7) {
    Path out{p.front()};
    for (size_t i = 1; i + 1 < p.size(); i++) {
        Vec3 u = normalize(p[i] - p[i - 1]), v = normalize(p[i + 1] - p[i]);
        float turn = std::acos(clampf(dot(u, v), -1, 1));
        if (turn < .02f) {
            out.push_back(p[i]);
            continue;
        }
        float room = .49f * std::min(length(p[i] - p[i - 1]), length(p[i + 1] - p[i]));
        float cut = std::min(room, bend * std::tan(turn * .5f)), r = cut / std::tan(turn * .5f);
        Vec3 start = p[i] - u * cut, center = p[i] + normalize(v - u) * (r / std::cos(turn * .5f));
        for (int k = 0; k <= steps; k++)
            out.push_back(center + Mat4::rotation_axis(cross(u, v), turn * k / steps)
                                       .transform_vector(start - center));
    }
    out.push_back(p.back());
    return out;
}

// Round tube carried by parallel transport along a dense path.
Mesh tube(const Path& p, float r, int n, MaterialId mat, PartId part) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    Vec3 dir = normalize(p[1] - p[0]), x = Basis::from_normal(dir).tangent;
    float arc = 0;
    for (size_t i = 0; i < p.size(); i++) {
        Vec3 in = i ? normalize(p[i] - p[i - 1]) : dir;
        Vec3 out = i + 1 < p.size() ? normalize(p[i + 1] - p[i]) : in;
        Vec3 t = normalize(in + out);
        x = normalize(x - t * dot(x, t));
        Vec3 y = cross(t, x);
        if (i) arc += length(p[i] - p[i - 1]);
        for (int j = 0; j <= n; j++) {
            float a = kTwoPi * (j % n) / n;
            Vec3 q = x * std::cos(a) + y * std::sin(a);
            m.positions.push_back(p[i] + q * r);
            m.normals.push_back(q);
            m.uvs.push_back({kTwoPi * r * j / n, arc});
        }
        if (i)
            for (int j = 0; j < n; j++) {
                uint32_t d = i * (n + 1) + j, c = d + 1, a = d - n - 1, b = a + 1;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
    }
    for (int end : {0, 1}) {
        Vec3 t = end ? p.back() - p[p.size() - 2] : p[0] - p[1];
        uint32_t base = m.positions.size(), ring = end ? (p.size() - 1) * (n + 1) : 0;
        for (int j = 0; j < n; j++) {
            Vec3 q = m.positions[ring + j];
            m.positions.push_back(q);
            m.normals.push_back(normalize(t));
            m.uvs.push_back({});
            if (j > 1) {
                uint32_t b = base + j - 1, d = base + j;
                m.indices.insert(m.indices.end(), {base, end ? b : d, end ? d : b});
            }
        }
    }
    geom_ops::compute_tangents(m);
    geom_ops::ensure_attrs(m);
    return m;
}

// Single-stroke capitals on a 4 x 6 grid, written as pairs of digits.
const std::map<char, std::vector<std::string>> glyphs = {
    {'A', {"002640", "1232"}},
    {'B', {"00063645443303", "3342413000"}},
    {'C', {"4536160501103041"}},
    {'D', {"00062644422000"}},
    {'E', {"46060040", "0333"}},
    {'F', {"460600", "0333"}},
    {'G', {"45361605011030414323"}},
    {'H', {"0006", "4046", "0343"}},
    {'I', {"2026"}},
    {'J', {"4641301001"}},
    {'K', {"0006", "460340"}},
    {'L', {"060040"}},
    {'M', {"0006234640"}},
    {'N', {"00064046"}},
    {'O', {"103041453616050110"}},
    {'P', {"00063645443303"}},
    {'R', {"00063645443303", "2340"}},
    {'S', {"453616050413334241301001"}},
    {'T', {"0646", "2620"}},
    {'U', {"060110304146"}},
    {'V', {"062046"}},
    {'W', {"0610233046"}},
    {'X', {"0046", "0640"}},
    {'Y', {"062346", "2320"}},
    {'0', {"103041453616050110"}},
    {'1', {"152620", "1030"}},
    {'2', {"05163645440040"}},
    {'3', {"05163645443313", "334241301001"}},
    {'4', {"30360242"}},
    {'5', {"460603334241301001"}},
    {'6', {"4536160501103041423303"}},
    {'7', {"064620"}},
    {'8', {"1304051636454433130201103041423313"}},
    {'9', {"0110304145361605041343"}},
    {'-', {"1333"}},
};

struct Kit {
    Mesh& mesh;
    PartId part;
    Mat4 frame{};
    Kit in(const Mat4& xf) const { return {mesh, part, frame * xf}; }
    Kit as(PartId id) const { return {mesh, id, frame}; }
    void add(const Mesh& m, const Mat4& xf = {}, float tint = 0) const {
        geom_ops::append_mesh(mesh, m, frame * xf, tint);
    }
    void box(Vec3 p, Vec3 size, MaterialId mat, float bevel = .004f, float tint = 0) const {
        add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), at(p), tint);
    }
    void lathe(const Profile& s, MaterialId mat, int n = 32, Vec3 p = {}, Vec3 dir = Z, float tint = 0) const {
        add(revolve(s, n, mat, part), axial(p, dir), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, MaterialId mat, int n = 10) const {
        float l = length(b - a);
        lathe({{0, 0}, {r, 0}, {r, l}, {0, l}}, mat, n, a, b - a);
    }
    void pipe(const Path& p, float r, MaterialId mat, float bend = 0, int n = 12) const {
        add(tube(bend > 0 ? fillet(p, bend) : p, r, n, mat, part));
    }
    // Rectangular bar whose local z stays as close to vertical as possible.
    Kit along(Vec3 a, Vec3 b) const {
        Vec3 u = normalize(b - a), v = normalize(cross(std::abs(u.z) > .99f ? Y : Z, u));
        return in(Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f));
    }
    void bar(Vec3 a, Vec3 b, float w, float h, MaterialId mat, float bevel = 0) const {
        along(a, b).box({}, {length(b - a), w, h}, mat, bevel);
    }
    void girder(Vec3 a, Vec3 b, float depth, float flange, MaterialId mat) const {
        auto k = along(a, b);
        float l = length(b - a), t = .06f * depth + .003f;
        k.box({}, {l, t * .7f, depth - 2 * t}, mat, 0);
        for (float s : {-.5f, .5f}) k.box(Z * (s * (depth - t)), {l, flange, t}, mat, 0);
    }
    // Upright prism over a convex counterclockwise outline, with a worn arris.
    void prism(const Profile& outline, float lo, float hi, MaterialId mat, float chamfer = .02f) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        Vec2 mid;
        for (Vec2 p : outline) mid += p * (1.f / outline.size());
        auto inset = [&](Vec2 p) { return p - (p - mid) * (chamfer / length(p - mid)); };
        auto face = [&](std::initializer_list<Vec3> points) {
            uint32_t k = m.positions.size(), n = points.size();
            m.positions.insert(m.positions.end(), points);
            for (uint32_t j = 2; j < n; j++) m.indices.insert(m.indices.end(), {k, k + j - 1, k + j});
        };
        for (size_t i = 0; i < outline.size(); i++) {
            Vec2 a = outline[i], b = outline[(i + 1) % outline.size()], c = inset(a), d = inset(b);
            float edge = hi - chamfer;
            face({{a.x, a.y, lo}, {b.x, b.y, lo}, {b.x, b.y, edge}, {a.x, a.y, edge}});
            face({{a.x, a.y, edge}, {b.x, b.y, edge}, {d.x, d.y, hi}, {c.x, c.y, hi}});
            face({{mid.x, mid.y, hi}, {c.x, c.y, hi}, {d.x, d.y, hi}});
            face({{mid.x, mid.y, lo}, {b.x, b.y, lo}, {a.x, a.y, lo}});
        }
        add(m);
    }
    void text(const std::string& s, float h, MaterialId mat, float bow = 0) const {
        float unit = h / 6, pen = .075f * h, pos = -.5f * unit * (6.1f * s.size() - 2.1f);
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        auto onto = [&](Vec2 p) {
            if (bow <= 0) return Vec3{p.x, p.y, 0};
            return Vec3{bow * std::sin(p.x / bow), p.y, bow * (std::cos(p.x / bow) - 1)};
        };
        for (char c : s) {
            auto it = glyphs.find(c);
            if (it != glyphs.end())
                for (auto& stroke : it->second)
                    for (size_t i = 2; i + 1 < stroke.size(); i += 2) {
                        Vec2 a{pos + (stroke[i - 2] - '0') * unit, (stroke[i - 1] - '3') * unit};
                        Vec2 b{pos + (stroke[i] - '0') * unit, (stroke[i + 1] - '3') * unit};
                        Vec2 u = (b - a) * (pen / length(b - a)), v{-u.y, u.x};
                        a = a - u, b = b + u;
                        int cuts = bow > 0 ? 6 : 1;
                        for (int c = 0; c <= cuts; c++) {
                            Vec2 q = a + (b - a) * (float(c) / cuts);
                            uint32_t k = m.positions.size();
                            m.positions.push_back(onto(q - v));
                            m.positions.push_back(onto(q + v));
                            if (c) m.indices.insert(m.indices.end(), {k - 2, k, k + 1, k - 2, k + 1, k - 1});
                        }
                    }
            pos += 6.1f * unit;
        }
        add(m);
    }
    // Bar grating on angle bearers, spanning the local y direction.
    void grating(Vec3 c, float sx, float sy, MaterialId mat) const {
        int n = std::max(2, int(sx / .042f));
        for (int i = 0; i <= n; i++) box(c + X * ((float(i) / n - .5f) * sx), {.005f, sy, .032f}, mat, 0);
        int m = std::max(2, int(sy / .12f));
        for (int i = 0; i <= m; i++) box(c + Y * ((float(i) / m - .5f) * sy) + Z * .012f, {sx, .006f, .007f}, mat, 0);
        for (float s : {-.5f, .5f}) {
            box(c + Vec3{0, s * sy, -.03f}, {sx + .05f, .05f, .1f}, mat, .003f);
            box(c + Vec3{s * sx, 0, -.03f}, {.05f, sy + .05f, .1f}, mat, .003f);
        }
    }
    // Vertical ladder in the local xz plane, climbed from the +y side.
    void ladder(float lo, float hi, MaterialId mat, bool cage, float standoff = .2f) const {
        for (float s : {-.225f, .225f}) {
            box({s, 0, (lo + hi) * .5f}, {.014f, .06f, hi - lo}, mat, .002f);
            for (float z = lo + .4f; z < hi - .2f; z += 2.2f) bar({s, 0, z}, {s, -standoff, z}, .05f, .01f, mat);
        }
        for (float z = lo + .3f; z < hi - .05f; z += .3f) rod({-.225f, 0, z}, {.225f, 0, z}, .011f, mat, 8);
        if (!cage || hi - lo < 3) return;
        Path hoop;
        for (int i = 0; i <= 12; i++) {
            float a = kPi * i / 12;
            hoop.push_back({.35f * std::cos(a), .06f + .62f * std::sin(a), 0});
        }
        float start = lo + 2.25f;
        int n = std::max(1, int(std::round((hi - start) / 1.1f)));
        for (int k = 0; k <= n; k++) {
            float z = lerpf(start, hi, float(k) / n);
            for (size_t i = 0; i + 1 < hoop.size(); i++) bar(hoop[i] + Z * z, hoop[i + 1] + Z * z, .006f, .045f, mat);
        }
        for (int i : {1, 4, 6, 8, 11}) box(hoop[i] + Z * ((start + hi) * .5f), {.035f, .006f, hi - start}, mat, 0);
    }
};

struct Site {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float wear = saturate(env.weathering);
    std::list<Mesh> stock{}; // Growth must not move meshes held by live kits

    // Painted finishes chalk toward road dust instead of the parent's rust.
    MaterialId finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0,
                      B from = B::GalvanizedSteel) {
        auto m = asset.custom_materials.get(mat_id(from));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        if (metal < .5f) {
            m.anisotropy = 0;
            m.weathering_tint = rgb * .45f + Vec3{.07f, .058f, .042f};
            m.bump_strength *= .4f;
            m.thermal_emissivity = .91f;
        }
        return asset.custom_materials.register_material(m);
    }
    // Trafficked slabs stay scoured, without the moss of sheltered castings.
    MaterialId slab(const char* name, Vec3 rgb, float nir) {
        auto m = asset.custom_materials.get(mat_id(B::CastConcrete));
        m.name = name;
        m.micro_detail = MicroDetailType::AsphaltPaving;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.bump_strength = .12f;
        m.roughness = .82f;
        m.weathering_tint = {.11f, .097f, .079f};
        return asset.custom_materials.register_material(m);
    }
    Kit group(const char* name, PartId part, Mat4 frame = {}) {
        auto& m = stock.emplace_back();
        m.name = name;
        return {m, part, frame};
    }

    InstanceGroup bolts{};
    void start_bolts(PartId part, MaterialId zinc) {
        Prototype p;
        p.name = "Hex nut on washer";
        Kit k{p.meshes.emplace_back(), part};
        k.lathe({{0, -.2f}, {1.05f, -.2f}, {1.05f, .16f}, {0, .16f}}, zinc, 12);
        k.lathe({{.86f, .16f}, {.86f, .84f}, {.7f, .95f}, {0, .95f}}, zinc, 6);
        k.lathe({{.44f, .9f}, {.44f, 1.5f}, {0, 1.55f}}, zinc, 8);
        bolts.prototype_index = asset.add_prototype(std::move(p));
    }
    void bolt(const Kit& k, Vec3 p, Vec3 dir, float r) {
        InstanceState st;
        st.part_override = k.part;
        if (hash_float(uint32_t(bolts.count()) * 7919u + 13u) < .22f * wear) st.material_override = mat_id(B::RustedSteel);
        bolts.add(k.frame * axial(p, dir) * Mat4::scale(r), st);
    }
    void bolt_circle(const Kit& k, Vec3 c, Vec3 dir, float radius, int n, float r) {
        auto f = Basis::from_normal(dir);
        for (int i = 0; i < n; i++) {
            Vec3 q = radial(kTwoPi * (i + .5f) / n, radius);
            bolt(k, c + f.tangent * q.x + f.bitangent * q.y, dir, r);
        }
    }

    // Rolled aggregate with a frayed margin that sinks through the subgrade.
    void apron(PartId part, Vec2 c, Vec2 half, float corner, MaterialId mat, float top, uint64_t key,
               float cell = .22f, float fray = .55f) {
        auto& m = stock.emplace_back();
        m.name = "Compacted aggregate";
        m.default_material = mat;
        m.default_part = part;
        Rng rng(seed.child("apron", key));
        Vec3 shift = rng.unit_sphere() * 41;
        Vec2 reach = half + Vec2(1.2f);
        float soft = std::min(.75f, .7f * std::min(half.x, half.y)); // Narrow strips keep a crown
        int nx = int(2 * reach.x / cell), ny = int(2 * reach.y / cell);
        std::vector<float> dist;
        for (int j = 0; j <= ny; j++)
            for (int i = 0; i <= nx; i++) {
                Vec2 p{(2.f * i / nx - 1) * reach.x, (2.f * j / ny - 1) * reach.y};
                Vec2 q{std::abs(p.x) - half.x + corner, std::abs(p.y) - half.y + corner};
                float d = length(Vec2{std::max(q.x, 0.f), std::max(q.y, 0.f)}) + std::min(0.f, std::max(q.x, q.y)) - corner;
                Vec3 w{p.x + c.x, p.y + c.y, 0};
                d += fray * (1.25f * gradient_noise(w * .45f + shift) + .55f * gradient_noise(w * 1.9f + shift) + .5f * gradient_noise(w * 5.3f + shift));
                float rough = .012f * gradient_noise(w * 3.4f + shift) + .02f * gradient_noise(w * .6f + shift);
                m.positions.push_back({w.x, w.y, lerpf(top + rough, -.11f, smoothstep(-soft, .35f, d))});
                m.uvs.push_back({w.x, w.y});
                SurfaceAttrs a;
                a.color_jitter = clampf(1.1f * gradient_noise(w * .9f + shift), -.8f, .8f);
                m.attrs.push_back(a);
                dist.push_back(d);
            }
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) {
                uint32_t a = j * (nx + 1) + i, b = a + 1, d = a + nx + 1, e = d + 1;
                if (std::min({dist[a], dist[b], dist[d], dist[e]}) > .4f) continue;
                m.indices.insert(m.indices.end(), {a, b, e, a, e, d});
            }
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);
    }

    // Loose stones and grass tufts over the graded pad. The predicate returns
    // the local density of each kind, so structures and tracks stay clear.
    template <class F> void strew(PartId stones, PartId plants, Vec2 lo, Vec2 hi, int count, int tufts, F density,
                                  float size = 1) {
        std::array<InstanceGroup, 4> rocks;
        for (int i = 0; i < 4; i++) {
            Prototype p;
            p.name = "Crushed stone";
            RockOptions o;
            o.subdivisions = 1;
            o.fracture_planes = 7;
            o.part = stones;
            o.material = mat_id(i % 2 ? B::SierraGranite : B::GravelRoad);
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", i), Vec3(1), o));
            rocks[i].prototype_index = asset.add_prototype(std::move(p));
        }
        for (int i = 0; i < count; i++) {
            Rng r(seed.child("strew", i));
            float x = r.range(lo.x, hi.x), y = r.range(lo.y, hi.y);
            Vec3 d = density(x, y);
            if (!r.chance(d.x)) continue;
            float s = size * (.012f + .042f * std::pow(r.uniform(), 3.f)), yaw = r.uniform() * kTwoPi;
            float sy = s * r.range(.6f, 1.f), sz = s * r.range(.45f, .8f);
            InstanceState st;
            st.tint_scale = Vec3(r.range(.55f, 1.15f));
            rocks[r.range_int(0, 3)].add(at({x, y, d.z + sz * .3f}) * Mat4::rotation_z(yaw) * Mat4::scale({s, sy, sz}), st);
        }
        for (auto& g : rocks)
            if (g.count()) asset.instances.push_back(std::move(g));

        float autumn = saturate(1 - 3.2f * std::abs(env.season - .3f)), life = saturate(.35f + .4f * env.moisture + .4f * autumn);
        std::array<InstanceGroup, 6> grass;
        for (int i = 0; i < 6; i++) {
            Prototype p;
            p.name = "Bunchgrass tuft";
            Rng r(seed.child("tuft", i));
            for (B kind : {B::LiveGrass, B::DryGrass}) {
                CurveSet c;
                c.material = mat_id(kind);
                c.part = plants;
                int n = kind == B::LiveGrass ? int(46 * life) : int(46 * (1.15f - life));
                for (int k = 0; k < n; k++) {
                    Vec2 q = r.disk();
                    float h = r.range(.45f, 1.1f), w = r.range(.004f, .009f), bend = r.range(.2f, .62f);
                    float droop = r.range(.5f, .95f), tint = r.range(-.8f, .8f);
                    Vec3 base{q.x * .16f, q.y * .16f, -.05f}, lean{q.x * bend + .1f, q.y * bend, 0};
                    c.add_strand({base, base + lean * (.35f * h) + Z * (.62f * h), base + lean * h + Z * (droop * h)},
                                 {w, w * .75f, .0006f}, tint);
                }
                if (!c.empty()) p.curves.push_back(std::move(c));
            }
            grass[i].prototype_index = asset.add_prototype(std::move(p));
        }
        for (int i = 0; i < tufts; i++) {
            Rng r(seed.child("grass", i));
            float x = r.range(lo.x, hi.x), y = r.range(lo.y, hi.y);
            Vec3 d = density(x, y);
            if (!r.chance(d.y * (1 - .97f * env.burn_severity))) continue;
            float s = r.range(.12f, .36f), yaw = r.uniform() * kTwoPi;
            InstanceState st;
            st.tint_scale = Vec3(r.range(.75f, 1.2f));
            grass[r.range_int(0, 5)].add(at({x, y, d.z - .01f}) * Mat4::rotation_z(yaw) * Mat4::scale(s), st);
        }
        for (auto& g : grass)
            if (g.count()) asset.instances.push_back(std::move(g));
    }

    void close(double mass) {
        for (auto& m : stock) asset.meshes.push_back(std::move(m));
        if (bolts.count()) asset.instances.push_back(std::move(bolts));
        geom_ops::populate_surface_attrs(asset);
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = mass;
    }
};

struct SteamField : Site {
    float height = clampf(params.get_float("separator_height", 8.6f), 6, 13);
    float body = clampf(params.get_float("separator_diameter", 2.3f), 1.4f, 3.4f) * .5f;
    float skirt = 1.75f, crown = height;
    Vec3 well{-10.5f, 3.2f, 0}, sep{1.2f, -1.6f, 0}, quiet{9.2f, -4.6f, 0};
    float hot = .33f, steam = .39f, brine = .2f; // Outer radii over insulation

    PartId vessel = asset.register_part("Cyclone separator vessel", "geothermal.separator");
    PartId platform = asset.register_part("Access platform and caged ladder", "structure.platform");
    PartId silencer = asset.register_part("Atmospheric flash silencer", "geothermal.silencer");
    PartId tree = asset.register_part("Wellhead master valve tree", "geothermal.wellhead");
    PartId cellar = asset.register_part("Concrete well cellar", "geothermal.foundation");
    PartId lines = asset.register_part("Insulated steam and brine lines", "geothermal.pipeline");
    PartId sleepers = asset.register_part("Concrete pipe sleepers", "geothermal.support");
    PartId valves = asset.register_part("Isolation and control valves", "geothermal.valve");
    PartId gauges = asset.register_part("Field instruments", "geothermal.instrument");
    PartId barrier = asset.register_part("Wellhead guard rail", "infrastructure.barrier");
    PartId gravel = asset.register_part("Compacted steam field yard", "ground.gravel");
    PartId plants = asset.register_part("Moss heath and grasses", "vegetation.grass");

    MaterialId jacket(const char* name, Vec3 rgb, float rough) {
        auto m = asset.custom_materials.get(finish(name, rgb, .38f, rough, .82f));
        m.weathering_tint = {.2f, .185f, .155f};
        m.anisotropy = .12f;
        m.bump_strength = .035f;
        return asset.custom_materials.set_material(m);
    }
    MaterialId clad = jacket("stucco_aluminum_jacket", {.47f, .48f, .485f}, .43f);
    MaterialId faded = jacket("oxidized_jacket", {.35f, .358f, .36f}, .56f);
    MaterialId strap = jacket("stainless_strap", {.4f, .405f, .41f}, .28f);
    MaterialId zinc = finish("site_galvanized", {.34f, .36f, .37f}, .26f, .45f, .84f);
    MaterialId frame = finish("structural_grey", {.2f, .215f, .22f}, .23f, .5f);
    MaterialId yellow = finish("handrail_yellow", {.67f, .37f, .022f}, .56f, .47f);
    MaterialId iron = finish("valve_blue_grey", {.075f, .105f, .13f}, .13f, .47f);
    MaterialId wheel = finish("handwheel_red", {.38f, .03f, .02f}, .4f, .46f);
    MaterialId stud = finish("stud_steel", {.14f, .137f, .13f}, .16f, .55f, .6f);
    MaterialId shellpaint = finish("silencer_green_grey", {.215f, .245f, .225f}, .27f, .6f);
    MaterialId black = finish("instrument_black", {.017f, .017f, .017f}, .03f, .5f);
    MaterialId dial = finish("dial_white", {.62f, .62f, .6f}, .58f, .3f);
    MaterialId concrete = slab("yard_concrete", {.245f, .235f, .21f}, .27f);
    MaterialId rust = mat_id(B::RustedSteel);
    MaterialId sinter() {
        auto m = asset.custom_materials.get(mat_id(B::GravelRoad));
        m.name = "silica_sinter";
        m.reflectance = Spectrum12::from_rgb_and_nir({.41f, .415f, .4f}, .4f);
        m.weathering_tint = {.3f, .29f, .26f};
        return asset.custom_materials.register_material(m);
    }
    MaterialId silica = sinter();

    // Rain washes the weathered jacket below each seam and wind-loaded edge.
    void age(Mesh& m, uint64_t key, float streak) {
        Rng r(seed.child("age", key));
        Vec3 shift = r.unit_sphere() * 47;
        for (size_t i = 0; i < m.positions.size(); i++) {
            Vec3 p = m.positions[i];
            float run = gradient_noise(shift + p * Vec3{3.6f, 3.6f, .28f}), wash = fbm(shift + p * .8f, 3);
            m.attrs[i].drip_factor = saturate(wear * (streak + 1.3f * run));
            m.attrs[i].wear = saturate(wear * streak * (.5f + 1.2f * wash));
            m.attrs[i].color_jitter = .38f * run + .25f * wash;
        }
    }

    void flange(const Kit& k, Vec3 c, Vec3 dir, float r, float t, MaterialId mat, int n = 16) {
        Vec3 u = normalize(dir);
        float out = r * 1.52f + .03f;
        for (float s : {-1.f, 1.f}) {
            k.lathe({{r * .8f, .004f}, {out, .004f}, {out, t}, {r * 1.2f, t + .006f}, {r, t * 2.1f}}, mat, 32, c, u * s);
            bolt_circle(k, c + u * (s * t), u * s, r * 1.28f + .015f, n, clampf(r * .1f, .011f, .026f));
        }
        k.lathe({{r * 1.12f, -.005f}, {r * 1.12f, .005f}}, stud, 24, c, u);
    }

    // Outside-screw gate valve: wedge body, bolted bonnet, yoke and rising stem.
    void gate(const Kit& site, Vec3 c, Vec3 axis, Vec3 up, float r, bool powered = false) {
        Vec3 z = normalize(up), x = normalize(axis);
        auto k = site.in(Mat4::from_basis(x, cross(z, x), z, c));
        float half = r * 1.75f;
        k.lathe({{r * .98f, -half}, {r * 1.08f, -half * .7f}, {r * 1.36f, -half * .4f}, {r * 1.42f, 0}, {r * 1.36f, half * .4f}, {r * 1.08f, half * .7f}, {r * .98f, half}},
                iron, 32, {}, X);
        flange(k, X * half, X, r, r * .2f + .012f, iron);
        flange(k, X * -half, X, r, r * .2f + .012f, iron);
        k.in(Mat4::scale({.72f, 1.18f, 1})).lathe({{r * 1.2f, 0}, {r * 1.18f, r * 1.7f}, {r * 1.5f, r * 1.78f}, {r * 1.5f, r * 2.02f}, {r * 1.15f, r * 2.08f}, {r * .75f, r * 2.6f}, {0, r * 2.62f}}, iron, 32);
        for (int i = 0; i < 12; i++) {
            Vec3 q = radial(kTwoPi * (i + .5f) / 12, r * 1.36f);
            bolt(k, {q.x * .72f, q.y * 1.18f, r * 2.03f}, Z, clampf(r * .09f, .01f, .022f));
        }
        float top = r * 4.5f;
        for (float s : {-1.f, 1.f}) k.bar({0, s * r * .62f, r * 2.5f}, {0, s * r * .36f, top}, r * .3f, r * .16f, iron, .003f);
        k.lathe({{0, 0}, {r * .55f, 0}, {r * .55f, r * .28f}, {0, r * .28f}}, iron, 20, Z * top);
        k.rod(Z * (r * 2.4f), Z * (top + r * 1.7f), r * .12f, stud, 12);
        if (powered) {
            k.box(Z * (top + r * .95f), {r * 1.5f, r * 1.6f, r * 1.35f}, wheel, .02f);
            k.rod({r * .7f, 0, top + r}, {r * 2.1f, 0, top + r}, r * .48f, wheel, 20);
            k.lathe({{0, 0}, {r * .55f, 0}, {r * .55f, .05f}, {0, .05f}}, black, 20, {0, r * .8f, top + r}, Y);
            return;
        }
        Path rim;
        float reach = r * 1.65f;
        for (int i = 0; i <= 28; i++) rim.push_back(radial(kTwoPi * i / 28, reach, top + r * .55f));
        k.pipe(rim, r * .1f + .006f, wheel, 0, 9);
        for (int i = 0; i < 5; i++) k.rod(Z * (top + r * .45f), radial(kTwoPi * i / 5, reach, top + r * .55f), r * .085f, wheel, 8);
        k.lathe({{0, 0}, {r * .3f, 0}, {r * .3f, r * .5f}, {0, r * .5f}}, wheel, 14, Z * (top + r * .3f));
    }

    void gauge(const Kit& k, Vec3 p, Vec3 out) {
        k.rod(p, p + Z * .16f, .009f, zinc, 8);
        k.lathe({{0, -.03f}, {.062f, -.03f}, {.066f, .02f}, {.054f, .024f}}, black, 20, p + Z * .22f, out);
        k.lathe({{.055f, .018f}, {0, .018f}}, dial, 20, p + Z * .22f, out);
        k.in(facing(p + Z * .22f + out * .0195f, out) * Mat4::rotation_z(.7f)).box({.015f, 0, 0}, {.045f, .006f, .001f}, black, 0);
    }

    // Jacketed line: straight sheets lap under straps, elbows read as gores.
    void line(const Path& route, float r, float bend, uint64_t key, float clean = 1) {
        Path p = fillet(route, bend, 9);
        std::vector<float> s{0};
        for (size_t i = 1; i < p.size(); i++) s.push_back(s.back() + length(p[i] - p[i - 1]));
        Path fine;
        for (size_t i = 0; i + 1 < p.size(); i++) {
            int n = std::max(1, int(length(p[i + 1] - p[i]) / .45f));
            for (int j = 0; j < n; j++) fine.push_back(lerp(p[i], p[i + 1], float(j) / n));
        }
        fine.push_back(p.back());
        auto k = group("Insulated line", lines);
        Mesh m = tube(fine, r, 30, clad, lines);
        age(m, key, .3f * clean);
        Rng rng(seed.child("jacket", key));
        // Replacement sheets differ in oxide from their neighbours.
        m.face_materials.assign(m.triangle_count(), clad);
        bool old = false;
        for (size_t i = 0; i < m.triangle_count(); i++) {
            if (i % 60 == 0 && (i / 60) % 2 == 0) old = rng.chance(.32f);
            if (old && i < (fine.size() - 1) * 60) m.face_materials[i] = faded;
        }
        k.add(m);
        auto ring = [&](Vec3 c, Vec3 d, float w, float proud, MaterialId mat) {
            k.lathe({{r - .002f, -w}, {r + proud, -w * .85f}, {r + proud, w * .85f}, {r - .002f, w}}, mat, 30, c, d);
        };
        size_t at_seg = 0;
        for (float d = .45f; d < s.back() - .2f; d += .92f) {
            while (at_seg + 2 < s.size() && s[at_seg + 1] < d) at_seg++;
            Vec3 dir = normalize(p[at_seg + 1] - p[at_seg]);
            ring(p[at_seg] + dir * (d - s[at_seg]), dir, .013f, .004f, strap);
        }
        for (size_t i = 1; i + 1 < p.size(); i++) ring(p[i], normalize(p[i + 1] - p[i - 1]), .011f, .006f, strap);
    }

    void sleeper(Vec3 p, Vec3 dir, float r, uint64_t key) {
        Rng rng(seed.child("sleeper", key));
        float settle = rng.range(-.018f, .008f), skew = rng.normal(0, .015f);
        Vec3 u = normalize(dir);
        auto k = group("Sleeper and shoe", sleepers, at({p.x, p.y, 0}) * Mat4::rotation_z(std::atan2(u.y, u.x) + skew));
        float top = p.z - r - .16f, w = r + .42f;
        Profile block{{-.21f, -w}, {.21f, -w}, {.21f, w}, {-.21f, w}};
        k.prism(block, -.55f, top + settle, concrete, .025f);
        k.box({0, 0, top + settle + .01f}, {.34f, 2 * r + .3f, .02f}, stud, 0);
        for (float s : {-1.f, 1.f}) {
            k.box({0, s * r * .42f, top + .09f}, {.42f, .012f, .16f}, zinc, 0);
            k.box({0, s * (r * .5f + .1f), top + .05f}, {.12f, .05f, .07f}, zinc, .003f); // Lateral guide lugs
            for (float x : {-.12f, .12f}) bolt(k, {x, s * (r + .08f), top + settle + .02f}, Z, .014f);
        }
        k.box({0, 0, top + .025f}, {.42f, r * 1.35f, .014f}, zinc, 0);
        k.lathe({{r + .002f, -.1f}, {r + .008f, -.095f}, {r + .008f, .095f}, {r + .002f, .1f}}, zinc, 30, {0, 0, p.z}, X);
    }

    void separator() {
        auto k = group("Separator shell", vessel, at(sep));
        float r = body;
        k.as(cellar).lathe({{0, -1.2f}, {r + .85f, -1.2f}, {r + .85f, .2f}, {r + .8f, .25f}, {0, .25f}}, concrete, 8);
        k.lathe({{r + .16f, .25f}, {r + .16f, .29f}, {r - .06f, .3f}}, frame, 48);
        bolt_circle(k, Z * .29f, Z, r + .08f, 20, .026f);
        k.lathe({{r - .1f, .28f}, {r - .1f, skirt}}, frame, 48);
        // The conical skirt leaves an arched access opening to the drain.
        k.in(facing(radial(kHalfPi, r - .1f, 0), Y)).box({0, .8f, 0}, {.62f, .95f, .05f}, mat_id(B::DarkInterior), .02f);
        for (float x : {-.35f, .35f}) k.box({x, r - .1f, .8f}, {.06f, .12f, 1.1f}, frame, .01f);
        k.box({0, r - .1f, 1.35f}, {.76f, .12f, .06f}, frame, .01f);

        // Insulated shell. Segments permit one jacket course per metre.
        Profile s{{r - .12f, skirt - .06f}, {r - .02f, skirt - .06f}, {r, skirt}};
        float shoulder = crown - r * .56f;
        int courses = int((shoulder - skirt) / .28f);
        for (int i = 1; i <= courses; i++) s.push_back({r, lerpf(skirt, shoulder, float(i) / courses)});
        for (int i = 1; i <= 12; i++) {
            float a = kHalfPi * i / 12;
            s.push_back({r * std::cos(a), shoulder + r * .56f * std::sin(a)});
        }
        s.back().x = 0;
        Mesh m = revolve(s, 64, clad, vessel);
        age(m, 90, .5f);
        k.add(m);
        for (float z = skirt + .04f; z < shoulder + .1f; z += .97f) {
            k.lathe({{r, z - .014f}, {r + .006f, z - .01f}, {r + .006f, z + .01f}, {r, z + .014f}}, strap, 64);
            k.lathe({{r + .001f, z + .028f}, {r + .001f, z + .034f}}, stud, 64);
        }
        for (int c = 0; c * .97f + skirt + .97f < shoulder + .3f; c++) {
            float a = .7f + c * 1.9f, z = skirt + .04f + .97f * c;
            k.bar(radial(a, r + .003f, z), radial(a, r + .003f, std::min(z + .97f, shoulder)), .008f, .034f, strap);
        }
        for (int i = 0; i < 12; i++)
            for (int j = 0; j < 6; j++) {
                float a = kTwoPi * i / 12, t0 = kHalfPi * j / 6.5f, t1 = kHalfPi * (j + 1) / 6.5f;
                k.rod(radial(a, r * std::cos(t0) + .002f, shoulder + r * .56f * std::sin(t0)), radial(a, r * std::cos(t1) + .002f, shoulder + r * .56f * std::sin(t1)), .007f, strap, 5);
            }
        // Manway with davit, facing the yard.
        float my = 3.15f;
        auto h = k.in(facing(radial(1.95f, r - .05f, my), radial(1.95f)));
        h.lathe({{.36f, 0}, {.36f, .2f}, {.45f, .2f}, {.45f, .25f}, {.45f, .3f}, {.4f, .31f}, {0, .33f}}, frame, 32);
        bolt_circle(h, Z * .3f, Z, .41f, 20, .018f);
        h.rod({.52f, -.35f, .24f}, {.52f, .42f, .24f}, .022f, frame);
        h.rod({.52f, .4f, .24f}, {0, .4f, .3f}, .02f, frame);
        // Level bridle, isolation cocks and gauge glass.
        for (float a : {2.65f}) {
            Vec3 q = radial(a, r + .28f);
            k.as(gauges).rod({q.x, q.y, 1.9f}, {q.x, q.y, 4.1f}, .045f, frame, 14);
            for (float z : {2.1f, 3.9f}) k.as(gauges).rod(radial(a, r - .05f, z), {q.x, q.y, z}, .03f, frame, 10);
            k.as(gauges).box({q.x + .07f * std::cos(a), q.y + .07f * std::sin(a), 3}, {.05f, .05f, 1.3f}, dial, .006f);
        }
        auto plate = k.as(gauges).in(facing(radial(1.22f, r + .012f, 4.2f), radial(1.22f)));
        plate.text(params.get_string("tag", "V-101"), .34f, black, r);

        // Relief valve pair at the crown, with a vertical discharge stack.
        for (float side : {-1.f, 1.f}) {
            Vec3 p{side * .48f, -.42f, crown - .12f};
            auto v = k.as(valves);
            v.rod(p + Z * -.15f, p + Z * .28f, .07f, frame, 16);
            flange(v, p + Z * .25f, Z, .07f, .025f, iron, 8);
            v.lathe({{.09f, .28f}, {.13f, .36f}, {.12f, .52f}, {.075f, .56f}, {.075f, .82f}, {.05f, .88f}, {0, .9f}}, wheel, 20, p);
            v.pipe({p + Vec3{0, 0, .44f}, p + Vec3{side * .3f, 0, .44f}, p + Vec3{side * .3f, 0, 1.55f}}, .065f, frame, .12f, 14);
        }
        walkway(k.as(platform));
    }

    void walkway(const Kit& k) {
        float deck = crown - 2.3f, in = body + .13f, out = body + 1.0f;
        auto spot = [&](float a, float r, float z) { return radial(a, r, z); };
        constexpr float a0 = .35f, a1 = 3.65f;
        int n = 26;
        // Annular bar grating follows short radial panels around the vessel.
        for (int i = 0; i < n; i++) {
            float a = lerpf(a0, a1, float(i) / n), b = lerpf(a0, a1, float(i + 1) / n);
            for (int j = 0; j <= 20; j++) {
                float r = lerpf(in, out, j / 20.f);
                k.bar(spot(a, r, deck), spot(b, r, deck), .006f, .032f, zinc);
            }
            for (float t : {0.f, .33f, .67f}) k.bar(spot(lerpf(a, b, t), in, deck + .012f), spot(lerpf(a, b, t), out, deck + .012f), .007f, .008f, zinc);
            k.bar(spot(a, out + .01f, deck - .05f), spot(b, out + .01f, deck - .05f), .012f, .16f, zinc);
            k.bar(spot(a, in - .01f, deck - .05f), spot(b, in - .01f, deck - .05f), .012f, .12f, zinc);
            for (float z : {.55f, 1.08f}) k.rod(spot(a, out - .02f, deck + z), spot(b, out - .02f, deck + z), .021f, yellow, 8);
            if (i % 3 == 0) k.rod(spot(a, out - .02f, deck), spot(a, out - .02f, deck + 1.08f), .023f, yellow, 8);
        }
        k.rod(spot(a1, out - .02f, deck), spot(a1, out - .02f, deck + 1.08f), .023f, yellow, 8);
        for (float z : {.55f, 1.08f}) k.rod(spot(a0, in + .05f, deck + z), spot(a0, out - .02f, deck + z), .021f, yellow, 8);
        for (int i = 0; i < 6; i++) {
            float a = lerpf(a0 + .08f, a1 - .08f, i / 5.f);
            k.girder(spot(a, body - .05f, deck - .13f), spot(a, out, deck - .13f), .14f, .08f, frame);
            k.bar(spot(a, body, deck - 1.0f), spot(a, out - .12f, deck - .2f), .07f, .07f, frame);
        }
        // Caged ladder meets the open end of the platform.
        float a = a1 + .22f;
        Vec3 foot = radial(a, body + .24f);
        k.in(at(foot) * Mat4::rotation_z(a - kHalfPi)).ladder(.25f, deck + 1.1f, yellow, true, .22f);
    }

    void muffler() {
        auto k = group("Silencer stack", silencer, at(quiet));
        constexpr float r = 1.62f, h = 6.6f;
        Profile base;
        for (int i = 0; i < 8; i++) {
            Vec3 p = radial(kTwoPi * (i + .5f) / 8, r + .75f);
            base.push_back({p.x, p.y});
        }
        k.as(cellar).prism(base, -.9f, .3f, concrete);
        Profile s{{r, .3f}};
        for (int i = 0; i <= 26; i++) s.push_back({r + .001f * i, lerpf(.32f, h, i / 26.f)});
        s.insert(s.end(), {{r + .09f, h + .01f}, {r + .09f, h + .09f}, {r - .07f, h + .09f}, {r - .07f, .5f}});
        Mesh m = revolve(s, 56, shellpaint, silencer);
        age(m, 91, .85f);
        m.face_materials.assign(m.triangle_count(), shellpaint);
        Rng rng(seed.child("scale"));
        Vec3 shift = rng.unit_sphere() * 31;
        for (size_t i = 0; i < m.triangle_count(); i++) {
            Vec3 p = m.positions[m.indices[3 * i]];
            float rr = length(Vec2{p.x, p.y});
            if (rr < r - .03f) {
                m.face_materials[i] = p.z > h - 1.4f ? rust : mat_id(B::DarkInterior);
                continue;
            }
            // Silica-laden mist stains the lip and dries in vertical runs.
            float run = gradient_noise(shift + Vec3{p.x * 2.7f, p.y * 2.7f, p.z * .22f}), drop = h - p.z;
            if (wear > .2f && run - .42f * drop > .18f - .3f * wear) m.face_materials[i] = silica;
            else if (run < -.44f + .24f * wear - .1f * p.z) m.face_materials[i] = rust;
        }
        k.add(m);
        k.lathe({{r - .06f, .55f}, {0, .55f}}, mat_id(B::DarkInterior), 32);
        for (float z : {1.35f, 2.65f, 3.95f, 5.25f}) k.lathe({{r, z - .06f}, {r + .11f, z - .055f}, {r + .11f, z - .035f}, {r + .012f, z - .03f}, {r + .012f, z + .03f}, {r + .11f, z + .035f}, {r + .11f, z + .055f}, {r, z + .06f}}, shellpaint, 56);
        for (int i = 0; i < 8; i++) {
            float a = kTwoPi * (i + .5f) / 8;
            k.bar(radial(a, r + .05f, .32f), radial(a, r + .05f, h - .05f), .016f, .11f, shellpaint);
            k.bar(radial(a, r + .02f, .33f), radial(a, r + .32f, .33f), .18f, .03f, shellpaint);
            bolt(k, radial(a, r + .24f, .345f), Z, .028f);
        }
        // Internal baffles remain visible through the open crown.
        for (int i = 0; i < 9; i++) k.box({(i - 4) * .34f, 0, h - .75f}, {.07f, 2 * std::sqrt(std::max(.1f, (r - .1f) * (r - .1f) - (i - 4) * (i - 4) * .1156f)), .9f}, rust, 0);
        for (float y : {-.7f, .7f}) k.box({0, y, h - .28f}, {2 * std::sqrt((r - .08f) * (r - .08f) - y * y), .1f, .12f}, rust, 0);
        k.as(platform).in(at(radial(.9f, r + .22f)) * Mat4::rotation_z(.9f - kHalfPi)).ladder(.3f, h + .9f, yellow, true, .2f);

        // Weir box and brine channel drain toward a sinter-rimmed sump.
        auto w = k.as(cellar);
        w.box({r + 1.45f, 0, .22f}, {1.9f, .16f, 1.1f}, concrete, .02f);
        for (float y : {-.72f, .72f}) w.box({r + 1.35f, y, .28f}, {2.7f, .16f, 1.2f}, concrete, .025f, y * .1f);
        w.box({r + 1.35f, 0, .0f}, {2.7f, 1.4f, .3f}, silica, 0);
        w.box({r + 1.3f, 0, .3f}, {2.6f, 1.28f, .04f}, mat_id(B::ShallowWater), 0);
    }

    void wellhead() {
        auto k = group("Well cellar", cellar, at(well));
        for (float s : {-1.f, 1.f}) {
            k.box({s * 1.62f, 0, -.42f}, {.28f, 3.52f, 1.2f}, concrete, .025f);
            k.box({0, s * 1.62f, -.42f}, {2.96f, .28f, 1.2f}, concrete, .025f);
        }
        k.box({0, 0, -.95f}, {3, 3, .1f}, mat_id(B::ConcreteDampAlgae), 0);
        auto g = k.as(platform);
        for (float s : {-1.f, 1.f}) {
            g.grating({s * .98f, 0, .16f}, .98f, 2.9f, zinc);
            g.grating({0, s * .98f, .16f}, .92f, .92f, zinc);
        }
        auto t = group("Christmas tree", tree, at(well));
        t.rod({0, 0, -.95f}, {0, 0, .32f}, .23f, rust, 32);
        t.lathe({{.23f, .1f}, {.31f, .14f}, {.31f, .3f}, {.23f, .34f}}, iron, 32);
        for (float s : {-1.f, 1.f}) {
            t.rod({0, 0, .22f}, {0, s * .52f, .22f}, .045f, iron, 14);
            gate(t.as(valves), {0, s * .62f, .22f}, Y, Z, .042f);
        }
        flange(t, Z * .42f, Z, .2f, .055f, iron, 16);
        // Side-mounted stem keeps the vertical bore clear for logging tools.
        gate(t, Z * .93f, Z, Y, .2f);
        t.lathe({{.2f, 1.3f}, {.24f, 1.36f}, {.24f, 1.9f}, {.2f, 1.96f}}, iron, 32);
        for (float s : {-1.f, 1.f}) {
            t.rod({0, 0, 1.63f}, {s * .46f, 0, 1.63f}, .17f, iron, 28);
            flange(t, {s * .46f, 0, 1.63f}, X, .16f, .045f, iron, 12);
        }
        gate(t, {-.86f, 0, 1.63f}, X, Z, .14f);
        t.lathe({{.0f, 0}, {.25f, 0}, {.25f, .06f}, {0, .07f}}, iron, 24, {-1.15f, 0, 1.63f}, -X);
        flange(t, Z * 2.0f, Z, .19f, .045f, iron, 16);
        gate(t, Z * 2.36f, Z, Y, .14f);
        t.lathe({{.16f, 2.62f}, {.25f, 2.64f}, {.25f, 2.71f}, {.12f, 2.74f}, {.1f, 2.86f}, {0, 2.88f}}, iron, 24);
        gauge(t.as(gauges), {.0f, .0f, 2.86f}, Y);
        gauge(t.as(gauges), {.33f, .0f, 1.8f}, Y);
        // Production wing with remotely operated valve.
        gate(t.as(valves), {.98f, 0, 1.63f}, X, Z, .18f, true);
        auto b = group("Guard rail", barrier, at(well));
        for (float sx : {-1.f, 1.f})
            for (float sy : {-1.f, 1.f}) {
                b.lathe({{0, -.7f}, {.075f, -.7f}, {.075f, 1.1f}, {.05f, 1.14f}, {0, 1.15f}}, yellow, 20, {sx * 2.5f, sy * 2.5f, 0});
                b.lathe({{.0765f, .75f}, {.0765f, .9f}}, black, 20, {sx * 2.5f, sy * 2.5f, 0});
            }
        for (float s : {-1.f, 1.f})
            for (float z : {.6f, 1.02f}) {
                b.rod({-2.5f, s * 2.5f, z}, {2.5f, s * 2.5f, z}, .03f, yellow, 12);
                b.rod({-2.5f, -2.5f, z}, {-2.5f, 2.5f, z}, .03f, yellow, 12);
            }
        b.box({0, 2.55f, .82f}, {.9f, .012f, .36f}, dial, 0);
        b.in(facing({0, 2.558f, .82f}, Y)).text("KJ-14", .22f, black);
    }

    void pipework() {
        float hz = 1.63f, wx = well.x, wy = well.y, inlet = sep.y + body - hot * .75f, rise = height * .58f;
        // Two-phase feed. The horizontal offset absorbs axial growth.
        line({{wx + 1.55f, wy, hz}, {-7.1f, wy, hz}, {-7.1f, wy + 4.3f, hz}, {-3.7f, wy + 4.3f, hz}, {-3.7f, inlet, hz}, {-1.55f, inlet, hz}, {-1.55f, inlet, rise}, {sep.x + .1f, inlet, rise}},
             hot, .85f, 0);
        int n = 0;
        for (Vec3 p : {Vec3{-7.95f, wy, hz}, {-5.4f, wy + 4.3f, hz}}) sleeper(p, X, hot, n++);
        for (Vec3 p : {Vec3{-7.1f, wy + 2.15f, hz}, {-3.7f, wy + 2.4f, hz}, {-3.7f, wy - .9f, hz}}) sleeper(p, Y, hot, n++);

        // Dry steam leaves the crown and drops to the cross-country main.
        float zs = 1.35f, y1 = 2.7f;
        line({{sep.x, sep.y, crown - .1f}, {sep.x, sep.y, crown + 1.25f}, {sep.x + 2.9f, sep.y, crown + 1.25f}, {sep.x + 2.9f, sep.y, zs + 2.4f},
              {sep.x + 2.9f, sep.y, zs}, {sep.x + 2.9f, y1, zs}, {6.6f, y1, zs}, {6.6f, y1 + 4.5f, zs}, {10.6f, y1 + 4.5f, zs}, {10.6f, y1, zs}, {17.4f, y1, zs}},
             steam, 1.0f, 1);
        for (Vec3 p : {Vec3{5.35f, y1, zs}, {8.6f, y1 + 4.5f, zs}, {13.4f, y1, zs}, {16.7f, y1, zs}}) sleeper(p, X, steam, n++);
        for (Vec3 p : {Vec3{6.6f, y1 + 2.2f, zs}, {10.6f, y1 + 2.2f, zs}}) sleeper(p, Y, steam, n++);
        auto k = group("Riser stanchion", sleepers, at({sep.x + 2.9f, sep.y - .95f, 0}));
        k.box({0, 0, .05f}, {.9f, .9f, 1.1f}, concrete, .03f);
        for (float x : {-.26f, .26f}) k.girder({x, 0, .58f}, {x, 0, 5.4f}, .2f, .15f, frame);
        for (float z : {2.6f, 5.2f}) {
            k.box({0, .2f, z}, {.72f, .5f, .1f}, frame, .004f);
            k.lathe({{steam + .004f, -.07f}, {steam + .02f, -.065f}, {steam + .02f, .065f}, {steam + .004f, .07f}}, zinc, 32, {0, .95f, z});
        }
        k.bar({-.26f, 0, .7f}, {.26f, 0, 2.5f}, .06f, .06f, frame);
        k.bar({.26f, 0, 2.7f}, {-.26f, 0, 5.1f}, .06f, .06f, frame);
        auto v = group("Line valves", valves);
        gate(v, {12.0f, y1, zs}, X, Z, .3f, true);
        flange(v, {17.4f, y1, zs}, X, .3f, .06f, iron, 20);

        // Separated brine drains through a level valve to the silencer.
        float zb = .92f;
        line({{sep.x, sep.y - .2f, zb}, {sep.x, sep.y - 3.1f, zb}, {4.4f, sep.y - 3.1f, zb}, {4.4f, quiet.y, zb}, {5.5f, quiet.y, zb}}, brine, .5f, 2);
        line({{6.35f, quiet.y, zb}, {6.95f, quiet.y, zb}, {6.95f, quiet.y, 2.05f}, {quiet.x - 1.4f, quiet.y, 2.05f}}, brine, .4f, 3);
        gate(v, {5.92f, quiet.y, zb}, X, Z, .17f, true);
        sleeper({2.6f, sep.y - 3.1f, zb}, X, brine, n++);
        sleeper({5.15f, quiet.y, zb}, X, brine, n++);

        // Condensate pot and small-bore trap discharge under the steam main.
        auto d = group("Condensate trap", lines);
        d.pipe({{14.9f, y1, zs - .2f}, {14.9f, y1, .42f}, {14.9f, y1 - 1.2f, .42f}, {14.9f, y1 - 1.2f, .12f}}, .035f, rust, .1f, 12);
        gate(d.as(valves), {14.9f, y1 - .6f, .42f}, Y, Z, .035f);

        // Instrument conduit runs on short unistrut stakes to a local panel.
        auto c = group("Field instrument panel", gauges, at({-1.0f, -5.4f, 0}));
        for (float x : {-.42f, .42f}) c.box({x, 0, .6f}, {.06f, .06f, 2.4f}, zinc, .003f);
        c.box({0, .14f, 1.25f}, {1.0f, .26f, .85f}, frame, .015f);
        c.box({0, .275f, 1.25f}, {.92f, .012f, .78f}, frame, .006f);
        c.box({0, .15f, 1.74f}, {1.15f, .42f, .025f}, zinc, .004f);
        c.pipe({{-.2f, .14f, .82f}, {-.2f, .14f, .1f}, {1.2f, .5f, .1f}, {2.2f, 2.5f, .1f}, {2.2f, 2.7f, 1.6f}}, .021f, zinc, .14f, 10);
        // Emergency vent bypass, fitted with a perforated rock-muffler cap.
        auto e = group("Bleed line", lines);
        e.pipe({{wx, wy - .85f, .22f}, {wx, wy - 3.4f, .22f}, {wx + .9f, wy - 5.2f, .22f}}, .04f, rust, .4f, 12);
    }

    void ground() {
        apron(gravel, {.8f, 0}, {17.3f, 9.6f}, 2.4f, mat_id(B::GravelRoad), .05f, 0, .2f, .9f);
        // Dissolved silica precipitates around the brine outlet and bleed line.
        apron(gravel, {quiet.x + 3.9f, quiet.y - .3f}, {3.7f, 2.9f}, 1.9f, silica, .075f, 1, .12f, .6f);
        apron(gravel, {well.x + .9f, well.y - 6.1f}, {1.9f, 1.6f}, 1.3f, silica, .066f, 2, .1f, .6f);
        CutoutVolume v;
        v.center = {.8f, 0, 0};
        v.half_extents = {18.6f, 11.2f, 2};
        v.blend_width = 7;
        asset.cutouts.push_back(v);
        v.center = well;
        v.half_extents = {1.5f, 1.5f, 1.5f};
        v.kind = CutoutVolume::Kind::ChannelTrough;
        v.target_z = -1.0f;
        v.blend_width = .12f;
        asset.cutouts.push_back(v);
        strew(gravel, plants, {-20, -13}, {21.5f, 13}, 26000, 21000, [&](float x, float y) {
            float d = std::max(std::abs(x - .8f) - 17.3f, std::abs(y) - 9.6f);
            if (std::max(std::abs(x - well.x), std::abs(y - well.y)) < 1.85f || length(Vec2{x - sep.x, y - sep.y}) < body + .95f ||
                length(Vec2{x - quiet.x, y - quiet.y}) < 2.5f || std::max(std::abs(x - quiet.x - 3), std::abs(y - quiet.y)) < .85f)
                return Vec3{};
            float clump = .5f + 1.25f * gradient_noise({x * .5f, y * .5f, 2});
            return Vec3{d < 0 ? .8f : .3f, saturate(clump) * (.7f * smoothstep(-1.1f, .7f, d) * smoothstep(3.3f, .6f, d) + .008f), d < -1 ? .048f : .004f};
        }, 1.35f);
        // Volcanic boulders pushed aside when the pad was graded.
        std::array<InstanceGroup, 3> g;
        for (int i = 0; i < 3; i++) {
            Prototype p;
            p.name = "Graded boulder";
            RockOptions o;
            o.subdivisions = 3;
            o.part = gravel;
            o.material = mat_id(i ? B::SierraGraniteMossy : B::SierraGranite);
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("boulder", i), {1, .82f, .66f}, o));
            g[i].prototype_index = asset.add_prototype(std::move(p));
        }
        for (int i = 0; i < 46; i++) {
            Rng r(seed.child("edge", i));
            float t = r.uniform() * 54, s = .16f + .5f * std::pow(r.uniform(), 2.2f), off = r.range(.7f, 2.4f), yaw = r.uniform() * kTwoPi;
            Vec3 p = t < 37 ? Vec3{t - 17.5f, -9.6f - off, 0} : Vec3{-17.f - off, t - 45.5f, 0};
            InstanceState st;
            st.tint_scale = Vec3(r.range(.4f, .75f));
            g[i % 3].add(at(p + Z * (.12f * s)) * Mat4::rotation_z(yaw) * Mat4::scale(s), st);
        }
        for (auto& b : g) asset.instances.push_back(std::move(b));
    }

    void build() {
        asset.asset_name = "geothermal_wellhead_separator";
        asset.category = "structure.energy";
        start_bolts(tree, stud);
        separator();
        muffler();
        wellhead();
        pipework();
        ground();
        auto& t = asset.terrain_hint;
        t.patch_radius = 32;
        t.slope_deg = .9f;
        t.relief_amplitude = .4f;
        t.ground_material = t.accent_material = mat_id(B::MossLichen);
        t.accent_radius = 14;
        t.grass_density = .9f * (1 - .95f * env.burn_severity);
        t.preferred_target_z = 3.6f;
        t.preferred_camera_dist = 25;
        close(118000);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    SteamField s{{out, seed, env, params}};
    s.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("geothermal_wellhead_separator", "structure.energy",
                    "Geothermal well pad with cyclone steam separator, flash silencer and expansion-loop pipelines", generate)
