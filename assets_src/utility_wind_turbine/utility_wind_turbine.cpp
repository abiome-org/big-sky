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

// Skin equal-length sections. An open section leaves its two edges creased.
Mesh loft(const std::vector<Path>& rings, bool closed, MaterialId mat, PartId part) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    uint32_t n = rings[0].size();
    for (size_t i = 0; i < rings.size(); i++)
        for (uint32_t j = 0; j < n; j++) {
            m.positions.push_back(rings[i][j]);
            if (!i || (!closed && !j)) continue;
            uint32_t c = i * n + j, d = i * n + (j + n - 1) % n;
            m.indices.insert(m.indices.end(), {d - n, c - n, c, d - n, c, d});
        }
    geom_ops::compute_normals(m);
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
    void railing(const Path& p, MaterialId mat, float h = 1.07f, bool toe = true) const {
        for (size_t i = 0; i + 1 < p.size(); i++) {
            Vec3 a = p[i], b = p[i + 1];
            int n = std::max(1, int(std::ceil(length(b - a) / 1.4f)));
            for (int k = i ? 1 : 0; k <= n; k++) {
                Vec3 q = lerp(a, b, float(k) / n);
                rod(q, q + Z * h, .021f, mat, 8);
                box(q + Z * .006f, {.09f, .09f, .012f}, mat, 0);
            }
            for (float z : {h, h * .53f}) rod(a + Z * z, b + Z * z, .019f, mat, 8);
            if (toe) bar(a + Z * .06f, b + Z * .06f, .006f, .1f, mat);
        }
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
    // Open-riser stair from the lower to the upper nosing.
    void stair(Vec3 a, Vec3 b, float w, MaterialId steel, MaterialId rail) const {
        Vec3 run{b.x - a.x, b.y - a.y, 0}, u = normalize(run), v = cross(Z, u);
        int n = std::max(2, int(std::round((b.z - a.z) / .19f)));
        auto k = in(Mat4::from_basis(u, v, Z, a));
        float l = length(run), h = b.z - a.z;
        for (int i = 1; i <= n; i++) {
            float t = (i - .5f) / n;
            k.box({t * l, 0, float(i) / n * h - .02f}, {l / n + .03f, w, .035f}, steel, .003f);
        }
        for (float s : {-.5f, .5f}) {
            k.bar({-.05f, s * w, -.06f}, {l, s * w, h - .06f}, .03f, .24f, steel, .003f);
            for (float t : {.05f, .5f, .95f}) k.rod({t * l, s * w, t * h}, {t * l, s * w, t * h + 1}, .02f, rail, 8);
            for (float z : {1.f, .52f}) k.rod({.05f * l, s * w, .05f * h + z}, {.95f * l, s * w, .95f * h + z}, .019f, rail, 8);
        }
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
    // Mottling comes from vertex attributes on shells smooth enough to need none.
    MaterialId smooth(const char* name, Vec3 rgb, float nir, float rough) {
        auto m = asset.custom_materials.get(finish(name, rgb, nir, rough));
        m.micro_detail = MicroDetailType::None;
        return asset.custom_materials.set_material(m);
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

struct Turbine : Site {
    float hub = clampf(params.get_float("hub_height", 80), 45, 140);
    float span = clampf(params.get_float("blade_length", 45), 20, 75);
    float size = span / 45;
    float yaw = deg_to_rad(params.get_float("yaw_deg", -17));
    float base_r = 2.15f * hub / 80, top_r = 1.28f * std::max(1.f, size);
    float deck = hub - 2.05f; // Yaw bearing plane
    float curb = .24f, plinth = .62f;

    PartId tower = asset.register_part("Tubular steel tower", "turbine.tower");
    PartId footing = asset.register_part("Gravity foundation", "turbine.foundation");
    PartId access = asset.register_part("Service door and stair", "turbine.access");
    PartId nacelle = asset.register_part("Nacelle housing", "turbine.nacelle");
    PartId cooler = asset.register_part("Rear cooler hood", "turbine.cooler");
    PartId rails = asset.register_part("Roof safety rails", "infrastructure.barrier");
    PartId sensors = asset.register_part("Wind instruments", "turbine.instrument");
    PartId beacon = asset.register_part("Aviation obstruction lights", "turbine.beacon");
    PartId rotor = asset.register_part("Spinner and pitch bearings", "turbine.hub");
    PartId blades = asset.register_part("Fiberglass blades", "turbine.blade");
    PartId electric = asset.register_part("Pad-mounted transformer", "energy.transformer");
    PartId gravel = asset.register_part("Crane pad and access track", "ground.gravel");
    PartId plants = asset.register_part("Pasture grasses", "vegetation.grass");

    MaterialId white = smooth("tower_light_grey", {.56f, .57f, .555f}, .53f, .42f);
    MaterialId gel = smooth("blade_gelcoat", {.61f, .62f, .605f}, .56f, .31f);
    MaterialId shell = smooth("nacelle_gelcoat", {.585f, .595f, .58f}, .54f, .36f);
    MaterialId red = finish("traffic_red_band", {.46f, .034f, .022f}, .47f, .37f);
    MaterialId eroded = finish("eroded_leading_edge", {.43f, .42f, .39f}, .41f, .68f);
    MaterialId zinc = finish("hot_dip_zinc", {.33f, .35f, .36f}, .25f, .46f, .82f);
    MaterialId joint = finish("seal_rubber", {.028f, .028f, .027f}, .04f, .78f);
    MaterialId core = finish("cooler_fins", {.052f, .056f, .06f}, .08f, .52f, .35f);
    MaterialId green = finish("transformer_green", {.045f, .098f, .052f}, .16f, .43f);
    MaterialId yellow = finish("safety_yellow", {.68f, .37f, .022f}, .56f, .48f);
    MaterialId ink = finish("sign_black", {.018f, .018f, .017f}, .03f, .6f);
    MaterialId lamp = finish("red_lens", {.38f, .012f, .01f}, .4f, .09f);
    MaterialId concrete = slab("foundation_concrete", {.27f, .258f, .23f}, .29f);

    float radius(float z) const {
        float t = saturate((z - plinth) / (deck - plinth));
        return lerpf(base_r, top_r, std::pow(t, 1.18f));
    }

    void ground() {
        // Mass concrete is mostly buried. An octagonal collar and the anchor
        // plinth are all that remain above the backfill.
        auto k = group("Octagonal gravity base", footing);
        Profile wide, buried;
        for (int i = 0; i < 8; i++) {
            Vec3 p = radial(kTwoPi * (i + .5f) / 8);
            wide.push_back(Vec2{p.x, p.y} * (base_r + 3.1f));
            buried.push_back(Vec2{p.x, p.y} * (base_r + 5.2f));
        }
        k.prism(buried, -2.4f, -.55f, concrete);
        k.prism(wide, -.9f, curb, concrete, .035f);
        k.lathe({{base_r + .72f, 0}, {base_r + .72f, plinth - .1f}, {base_r + .67f, plinth - .05f}, {0, plinth - .05f}},
                concrete, 72);
        k.lathe({{base_r + .3f, plinth - .06f}, {base_r + .3f, plinth}, {base_r - .1f, plinth}}, zinc, 72);
        for (float r : {base_r + .2f, base_r - .02f + .11f}) bolt_circle(k, Z * plinth, Z, r, 84, .028f);

        apron(gravel, {0, 0}, {12.5f, 11.5f}, 9, mat_id(B::GravelRoad), .07f, 0);
        apron(gravel, {-20, 4}, {12, 8}, 1.5f, mat_id(B::GravelRoad), .055f, 1, .26f);
        apron(gravel, {-47, 6}, {19, 2.35f}, .5f, mat_id(B::GravelRoad), .04f, 2, .2f, .32f);
        // Beyond the surfaced track only two wheel ruts continue over the turf.
        for (float side : {-.95f, .95f})
            apron(gravel, {-70, 6 + side}, {7, .28f}, .2f, mat_id(B::DampSoil), .015f, side > 0 ? 3 : 4, .12f, .3f);
        auto grade = [&](Vec3 c, Vec3 half, float blend) {
            CutoutVolume v;
            v.center = c;
            v.half_extents = half;
            v.blend_width = blend;
            asset.cutouts.push_back(v);
        };
        grade({0, 0, 0}, {15, 14, 3}, 9);
        grade({-20, 4, 0}, {14, 10, 2}, 7);
        grade({-52, 6, 0}, {27, 4, 2}, 6);
        strew(gravel, plants, {-78, -20}, {20, 21}, 16000, 30000, [&](float x, float y) {
            float r = length(Vec2{x, y});
            auto rect = [&](float cx, float cy, float hx, float hy) {
                return std::max(std::abs(x - cx) - hx, std::abs(y - cy) - hy);
            };
            float d = std::min({r - 12.2f, rect(-20, 4, 12, 8), rect(-47, 6, 19, 2.35f)});
            if (r < base_r + 3.3f || rect(-7.6f, 6.3f, 1.8f, 1.6f) < 0) return Vec3{};
            // Tyres sweep loose stones toward the margins and the crown.
            float track = std::abs(std::abs(y - 6) - .95f);
            float bare = x < -28 ? smoothstep(.2f, .5f, track) : .5f;
            float weeds = x < -28 ? .22f * smoothstep(.35f, .1f, std::abs(y - 6)) : .006f;
            return Vec3{d < .5f ? .8f * bare : .04f, d < -.35f ? weeds : .42f * smoothstep(-.35f, 1.6f, d) * smoothstep(8.f, 1.f, d) + .12f * smoothstep(0, 1.f, d),
                        d < -.7f ? .055f : .005f};
        }, 1.5f);
    }

    void mast() {
        auto k = group("Rolled tower cans", tower);
        Rng r(seed.child("tower"));
        Vec3 shift = r.unit_sphere() * 37;
        Profile wall;
        int rows = int((deck - plinth) / .8f);
        for (int i = 0; i <= rows; i++) {
            float z = lerpf(plinth, deck, float(i) / rows);
            wall.push_back({radius(z), z});
        }
        Mesh m = revolve(wall, 80, white, tower);
        for (size_t i = 0; i < m.positions.size(); i++) {
            Vec3 p = m.positions[i];
            float a = std::atan2(p.y, p.x), h = p.z / deck;
            // Bearing grease escapes at the yaw deck. Road dust stays low.
            float grease = std::exp((p.z - deck) * .16f) * smoothstep(-.02f, .42f, gradient_noise(shift + Vec3{std::cos(a) * 3.4f, std::sin(a) * 3.4f, p.z * .03f}));
            float streak = gradient_noise(shift + Vec3{std::cos(a) * 5, std::sin(a) * 5, p.z * .07f});
            float can = value_noise({std::floor(p.z / 2.9f), 7, shift.x}) - .5f;
            auto& s = m.attrs[i];
            s.drip_factor = saturate(wear * (.85f * grease + .5f * std::max(0.f, streak) + .35f * std::exp(-h * 30)));
            s.wear = saturate(wear * (.75f * grease + .3f * std::exp(-p.z * .5f)));
            s.color_jitter = .16f * can + .2f * streak - .55f * wear * grease;
        }
        k.add(m);
        // Circumferential shop welds, then the bolted joints between lifts.
        for (float z = plinth + 2.9f; z < deck - 1; z += 2.9f)
            k.lathe({{radius(z) - .01f, z - .012f}, {radius(z) + .004f, z}, {radius(z) - .01f, z + .012f}}, white, 72, {}, Z, -.35f);
        for (float f : {.215f, .47f, .735f}) {
            float z = plinth + f * (deck - plinth), q = radius(z);
            k.lathe({{q - .02f, z - .11f}, {q + .085f, z - .1f}, {q + .085f, z - .006f}, {q - .01f, z - .006f}}, white, 80);
            k.lathe({{q - .01f, z + .006f}, {q + .085f, z + .006f}, {q + .085f, z + .1f}, {q - .02f, z + .11f}}, white, 80);
            k.lathe({{q + .055f, z - .007f}, {q + .055f, z + .007f}}, joint, 80);
            for (float s : {-1.f, 1.f}) bolt_circle(k, Z * (z + s * .1f), Z * s, q + .044f, 90, .021f);
        }
        k.lathe({{top_r, deck - .3f}, {top_r + .16f, deck - .22f}, {top_r + .16f, deck + .02f}, {top_r, deck + .02f}}, zinc, 72);

        // Site number on the approach side.
        float z = 7.4f, a = deg_to_rad(80);
        k.in(facing(radial(a, radius(z) + .022f, z), radial(a))).text(params.get_string("unit", "WT 07"), 1.05f, ink, radius(z));
    }

    void door() {
        float a = deg_to_rad(80), sill = 2.05f, q = radius(sill + 1);
        auto k = group("Door and landing", access, facing(radial(a, q, 0), radial(a)));
        // Local x runs across the door, y is up and z leaves the shell.
        Mesh m;
        auto oval = [&](float w, float h, float lo, float hi, MaterialId mat) {
            std::vector<Path> rings;
            for (auto [z, s] : {std::pair{lo, 1.f}, {hi - .015f, 1.f}, {hi, .975f}, {hi + .001f, .0f}}) {
                Path p;
                for (int i = 0; i < 40; i++) {
                    float t = kTwoPi * i / 40, c = std::cos(t), d = std::sin(t);
                    p.push_back({s * w * std::copysign(std::pow(std::abs(c), .42f), c),
                                 sill + 1.12f + s * h * std::copysign(std::pow(std::abs(d), .42f), d), z});
                }
                rings.push_back(std::move(p));
            }
            k.add(loft(rings, true, mat, access));
        };
        oval(.61f, 1.24f, -.3f, .1f, white);
        oval(.53f, 1.16f, 0, .112f, joint);
        oval(.505f, 1.135f, 0, .135f, shell);
        for (int i = 0; i < 9; i++) k.box({0, sill + .5f + .055f * i, .142f}, {.5f, .032f, .02f}, core, .003f);
        k.rod({.36f, sill + 1.05f, .16f}, {.36f, sill + 1.32f, .16f}, .016f, zinc);
        for (float y : {.45f, 1.75f}) k.box({-.5f, sill + y, .13f}, {.08f, .2f, .07f}, zinc);
        k.box({0, sill + 1.72f, .14f}, {.27f, .3f, .008f}, yellow, 0);
        k.in(at({0, sill + 1.75f, .147f})).text("HV", .13f, ink);
        k.box({0, sill + 2.62f, .16f}, {.34f, .13f, .2f}, zinc);
        k.box({0, sill + 2.55f, .19f}, {.28f, .02f, .15f}, shell, 0);

        // The landing uses world axes: x across the door, y outward, z up.
        auto s = group("Galvanized service stair", access, at(radial(a, q, 0)) * Mat4::rotation_z(a - kHalfPi));
        s.grating({0, .85f, sill - .05f}, 1.55f, 1.5f, zinc);
        for (float x : {-.72f, .72f})
            for (float y : {.45f, 1.55f}) {
                float foot = q + y < base_r + 3.f ? (q + y < base_r + .7f ? plinth - .05f : curb) : 0;
                s.box({x, y, (foot + sill) * .5f - .05f}, {.08f, .08f, sill - foot - .1f}, zinc);
                s.box({x, y, foot + .012f}, {.22f, .22f, .025f}, zinc);
            }
        s.railing({{-.76f, .12f, sill}, {-.76f, 1.58f, sill}, {.76f, 1.58f, sill}}, yellow);
        s.stair({3.35f, .92f, curb}, {.8f, .92f, sill - .02f}, .92f, zinc, yellow);
    }

    // A rounded rectangular section normal to the machine axis.
    static Path section(float y, float w, float h, float z, float power, int n = 56) {
        Path p;
        for (int i = 0; i < n; i++) {
            float a = kTwoPi * i / n, s = std::sin(a), c = std::cos(a);
            p.push_back({.5f * w * std::copysign(std::pow(std::abs(s), 2 / power), s), y,
                         z + .5f * h * std::copysign(std::pow(std::abs(c), 2 / power), c)});
        }
        return p;
    }

    void head() {
        Mat4 frame = at(Z * deck) * Mat4::rotation_z(yaw) * Mat4::scale(std::max(.8f, size));
        auto k = group("Glass-fibre nacelle", nacelle, frame);
        struct Station { float y, w, h, z, power; };
        constexpr Station body[] = {{-7.62f, .02f, .02f, 2.2f, 5},   {-7.62f, 2.7f, 2.45f, 2.2f, 5}, {-7.56f, 2.86f, 2.62f, 2.2f, 5},
                                    {-7.4f, 2.98f, 2.76f, 2.2f, 5.4f}, {-5.6f, 3.46f, 3.44f, 2.14f, 6}, {-3.4f, 3.72f, 3.8f, 2.1f, 6.4f},
                                    {-.5f, 3.78f, 3.9f, 2.09f, 6.4f}, {1.3f, 3.68f, 3.82f, 2.08f, 5.6f}, {2.25f, 3.42f, 3.54f, 2.07f, 4},
                                    {2.82f, 3.02f, 3.08f, 2.06f, 2.7f}, {3.02f, 2.7f, 2.72f, 2.06f, 2.2f}, {3.02f, .02f, .02f, 2.06f, 2}};
        std::vector<Path> rings;
        for (size_t i = 0; i + 1 < std::size(body); i++) {
            int n = i > 2 && i < 8 ? 7 : 2;
            for (int j = 0; j < n; j++) {
                float t = float(j) / n;
                const auto &a = body[i], &b = body[i + 1];
                auto mix = [&](float u, float v) { return lerpf(u, v, t); };
                rings.push_back(section(mix(a.y, b.y), mix(a.w, b.w), mix(a.h, b.h), mix(a.z, b.z), mix(a.power, b.power)));
            }
        }
        rings.push_back(section(3.02f, .02f, .02f, 2.06f, 2));
        Mesh hull = loft(rings, true, shell, nacelle);
        for (size_t i = 0; i < hull.positions.size(); i++) {
            Vec3 p = hull.positions[i];
            float wash = gradient_noise({p.x * 2.2f, p.y * 2.2f, p.z * .4f});
            hull.attrs[i].drip_factor = saturate(wear * (.35f + wash) * smoothstep(3.2f, .2f, p.z));
            hull.attrs[i].color_jitter = .22f * wash;
        }
        k.add(hull);
        // Moulded panel joints and service bands.
        auto band = [&](float y, float w, float h, float z, float power) {
            std::vector<Path> r;
            for (float s : {-.018f, .018f}) r.push_back(section(y + s, w + .012f, h + .012f, z, power, 64));
            k.add(loft(r, true, joint, nacelle));
        };
        band(-3.4f, 3.72f, 3.8f, 2.1f, 6.4f);
        band(-.5f, 3.78f, 3.9f, 2.09f, 6.4f);
        band(-5.6f, 3.46f, 3.44f, 2.14f, 6);
        for (float s : {-1.f, 1.f}) {
            k.bar({s * 1.888f, -3.3f, 1.7f}, {s * 1.892f, 1.0f, 1.7f}, .02f, .03f, joint);
            // Gearbox and generator inlets lie on the nearly flat flanks.
            for (float y : {-2.1f, -4.6f}) {
                float x = y < -4 ? 1.785f : 1.88f;
                k.box({s * x, y, 2.75f}, {.05f, 1.15f, .72f}, core, 0);
                for (int i = 0; i < 9; i++) k.box({s * (x + .03f), y, 2.44f + .078f * i}, {.045f, 1.12f, .035f}, shell, .003f);
            }
            auto side = k.in(facing({s * 1.905f, .45f, 2.55f}, X * s));
            side.text(params.get_string("unit", "WT 07"), .62f, ink);
        }
        // Yaw skirt meets the slewing ring beneath the floor.
        k.lathe({{top_r + .3f, -.05f}, {top_r + .34f, .1f}, {top_r + .34f, .45f}}, shell, 64);
        k.lathe({{top_r + .1f, -.03f}, {top_r + .27f, -.02f}}, joint, 64);

        // Passive cooler: a finned radiator held in the free stream between
        // two swept cheeks, behind the roof access hatch.
        auto c = k.as(cooler);
        for (float s : {-1.f, 1.f}) {
            Profile cheek{{-7.55f, 3.2f}, {-4.75f, 3.7f}, {-5.45f, 5.75f}, {-7.1f, 5.75f}};
            // prism() extrudes upward; stand it on its side for the cheek.
            auto p = c.in(Mat4::from_basis(Y, Z, X, X * (s * 1.62f)));
            p.prism(cheek, -.045f, .045f, shell, .02f);
        }
        c.box({0, -6.27f, 5.77f}, {3.42f, 1.75f, .09f}, shell, .03f);
        c.box({0, -6.2f, 4.72f}, {3.16f, .2f, 1.86f}, core, 0);
        for (int i = 0; i <= 38; i++) c.box({-1.56f + i * 3.12f / 38, -6.2f, 4.72f}, {.012f, .28f, 1.82f}, zinc, 0);
        for (float x : {-.53f, .53f}) c.box({x, -6.2f, 4.72f}, {.07f, .32f, 1.88f}, shell, .01f);
        for (float z : {3.83f, 5.64f}) c.rod({-1.58f, -6.02f, z}, {1.58f, -6.02f, z}, .055f, zinc);

        for (auto [y, w] : {std::pair{-3.0f, .95f}, {-.95f, .8f}}) {
            k.box({0, y, 4.055f}, {w, w, .11f}, shell, .03f);
            k.box({0, y, 4.0f}, {w + .1f, w + .1f, .07f}, joint, 0);
            k.rod({w * .3f, y - .12f, 4.14f}, {w * .3f, y + .12f, 4.14f}, .016f, zinc);
        }
        auto r = k.as(rails);
        for (float s : {-1.f, 1.f}) r.railing({{s * 1.32f, -4.5f, 4.0f}, {s * 1.32f, 1.35f, 3.98f}}, yellow, .95f, false);
        r.railing({{-1.32f, 1.35f, 3.98f}, {1.32f, 1.35f, 3.98f}}, yellow, .95f, false);
        r.box({0, -1.6f, 4.045f}, {.62f, 4.9f, .02f}, joint, 0); // Non-slip walkway

        // Redundant wind instruments, with obstruction lights at both ends.
        auto w = k.as(sensors);
        for (float s : {-1.f, 1.f}) {
            Vec3 foot{s * .95f, -6.3f, 5.8f};
            w.rod(foot, foot + Z * 1.25f, .028f, zinc);
            w.rod(foot + Vec3{-.32f, 0, .95f}, foot + Vec3{.32f, 0, .95f}, .017f, zinc);
            Vec3 cup = foot + Z * 1.3f;
            w.lathe({{0, -.07f}, {.045f, -.05f}, {.045f, .06f}, {0, .08f}}, ink, 16, cup);
            if (s < 0)
                for (int i = 0; i < 3; i++) {
                    Vec3 d = radial(kTwoPi * i / 3 + .4f, .19f);
                    w.rod(cup, cup + d, .008f, ink, 6);
                    w.lathe({{0, -.055f}, {.04f, -.035f}, {.055f, 0}, {.045f, 0}}, ink, 12, cup + d, cross(Z, d));
                }
            else {
                w.bar(cup + Y * -.32f, cup + Y * .2f, .014f, .014f, ink);
                w.box(cup + Vec3{0, -.38f, .03f}, {.008f, .2f, .2f}, ink, 0);
            }
            Vec3 lens{s * 1.45f, -4.98f, 5.83f - 1.75f};
            auto b = k.as(beacon);
            if (s > 0) lens = {0, -6.85f, 5.82f};
            b.lathe({{.15f, 0}, {.15f, .1f}, {.12f, .13f}, {0, .13f}}, zinc, 24, lens);
            b.lathe({{.115f, .13f}, {.125f, .2f}, {.12f, .33f}, {.08f, .4f}, {0, .42f}}, lamp, 24, lens);
        }

        // Rotor frame: +z upwind along a shaft tilted five degrees nose-up.
        Vec3 axis{0, std::cos(deg_to_rad(5)), std::sin(deg_to_rad(5))};
        Mat4 hubframe = frame * Mat4::from_basis(X * -1, cross(axis, X * -1), axis, {0, 4.35f, 2.05f});
        auto h = group("Spinner", rotor, hubframe);
        h.lathe({{1.1f, -1.28f}, {1.62f, -1.24f}, {1.72f, -1.12f}, {1.8f, -.55f}, {1.82f, 0}, {1.76f, .55f}, {1.6f, 1.05f},
                 {1.33f, 1.5f}, {.98f, 1.85f}, {.58f, 2.08f}, {.25f, 2.17f}, {0, 2.19f}}, gel, 72);
        h.lathe({{1.3f, -1.5f}, {1.3f, -1.2f}}, ink, 48);
        float azimuth = deg_to_rad(params.get_float("rotor_azimuth_deg", 37));
        for (int i = 0; i < 3; i++) {
            Mat4 turn = Mat4::rotation_z(azimuth + kTwoPi * i / 3);
            auto root = h.in(turn);
            root.lathe({{1.16f, 1.05f}, {1.16f, 1.72f}, {1.1f, 1.8f}, {.9f, 1.8f}}, gel, 48, {}, X);
            root.lathe({{1.06f, 1.8f}, {1.06f, 1.86f}, {.9f, 1.86f}}, joint, 48, {}, X);
            bolt_circle(root, X * 1.8f, X, 1.1f, 48, .024f);
            bool lost = i == 1 && env.wind_damage > .8f;
            blade(root.as(blades), seed.child("blade", i), lost ? .58f : 1.f);
        }
    }

    void blade(const Kit& k, Seed key, float intact) {
        Rng r(key);
        Vec3 shift = r.unit_sphere() * 29;
        constexpr int around = 48;
        std::vector<float> stations;
        for (int i = 0; i <= 72; i++) stations.push_back(i / 72.f);
        for (float s : {.752f, .84f, .908f, .985f, .994f}) stations.push_back(s);
        std::sort(stations.begin(), stations.end());
        std::vector<Path> rings;
        std::vector<float> at_ring;
        for (float t : stations) {
            if (t > intact) break;
            // Cylindrical root, widest chord near one fifth span, slender tip.
            float swell = smoothstep(.03f, .19f, t);
            float chord = lerpf(1.95f, 3.55f, swell);
            if (t > .19f) chord = lerpf(3.55f, .82f, std::pow((t - .19f) / .81f, .82f));
            chord *= std::sqrt(std::max(.004f, 1 - std::pow(smoothstep(.955f, 1.002f, t), 2.f)));
            float thick = lerpf(.42f, .17f, smoothstep(.12f, .6f, t));
            float beta = deg_to_rad(lerpf(15.5f, -.8f, std::pow(smoothstep(.02f, 1.1f, t), .55f)) + 2.f);
            float reach = 1.86f + t * (span / size);
            // Prebend and coning clear the tower under gust loading.
            Vec3 c{reach, 0, reach * std::tan(deg_to_rad(2.5f)) + 2.1f * std::pow(t, 2.3f)};
            Vec3 aft{0, std::cos(beta), -std::sin(beta)}, suction{0, -std::sin(beta), -std::cos(beta)};
            Path ring;
            for (int j = 0; j <= around; j++) {
                float a = -kTwoPi * j / around, x = .5f + .5f * std::cos(a), up = a < -kPi ? 1.f : -1.f;
                float q = 5 * thick * (.2969f * std::sqrt(x) - .126f * x - .3516f * x * x + .2843f * x * x * x - .1036f * x * x * x * x);
                float foil = up * std::max(.0012f, q) + .13f * x * (1 - x);
                float y = lerpf(.5f * std::sin(a), foil, swell);
                float axis = lerpf(.5f, .31f, swell);
                ring.push_back(c + aft * ((x - axis) * chord) + suction * (y * chord));
            }
            rings.push_back(std::move(ring));
            at_ring.push_back(t);
        }
        Mesh m = loft(rings, false, gel, blades);
        m.face_materials.assign(m.triangle_count(), gel);
        for (size_t i = 0; i < m.triangle_count(); i++) {
            uint32_t v = m.indices[3 * i + 2], row = v / (around + 1), col = v % (around + 1);
            float t = .5f * (at_ring[row] + at_ring[row - 1]);
            if ((t > .752f && t < .84f) || (t > .908f && t < .985f)) m.face_materials[i] = red;
            else if (t > .7f && wear > .3f && std::abs(int(col) - around / 2) < 2) m.face_materials[i] = eroded;
        }
        for (size_t i = 0; i < m.positions.size(); i++) {
            Vec3 p = m.positions[i];
            float film = gradient_noise(Vec3{p.x * .35f, p.y * 2.2f, p.z} + shift);
            m.attrs[i].color_jitter = .24f * film;
            m.attrs[i].wear = saturate(wear * (.18f + .4f * film) * (p.x < 14 ? 1.5f : .6f));
        }
        // The broken shell exposes a dark spar cavity at the fracture.
        m.double_sided = intact < 1;
        k.add(m);
        k.lathe({{.985f, 1.84f}, {.985f, 2.3f}}, gel, 40, {}, X);
        for (float t : {.55f, .73f, .89f}) {
            float reach = 1.86f + t * (span / size);
            if (t < intact) k.box({reach, 0, reach * std::tan(deg_to_rad(2.5f)) + 2.1f * std::pow(t, 2.3f) + .11f}, {.09f, .09f, .02f}, zinc, 0);
        }
    }

    void transformer() {
        auto k = group("Step-up transformer", electric, at({-7.6f, 6.3f, 0}) * Mat4::rotation_z(.06f));
        k.as(footing).box({0, 0, -.12f}, {3.2f, 2.8f, .62f}, concrete, .03f);
        float z = .19f;
        k.box({0, -.25f, z + .95f}, {2.15f, 1.35f, 1.86f}, green, .02f);
        k.box({0, .74f, z + .82f}, {2.25f, .62f, 1.62f}, green, .02f);
        k.box({0, .74f, z + 1.66f}, {2.33f, .72f, .06f}, green, .015f);
        k.box({0, -.25f, z + 1.91f}, {2.25f, 1.45f, .06f}, green, .015f);
        k.box({0, 1.056f, z + .84f}, {.02f, .012f, 1.5f}, joint, 0);
        for (float s : {-1.f, 1.f}) {
            k.rod({s * .12f, 1.08f, z + .72f}, {s * .12f, 1.08f, z + .98f}, .017f, zinc);
            for (float h : {.35f, 1.35f}) k.box({s * 1.1f, 1.05f, z + h}, {.05f, .05f, .16f}, zinc, 0);
            k.box({s * .62f, 1.055f, z + 1.12f}, {.34f, .01f, .28f}, yellow, 0);
            k.in(facing({s * .62f, 1.064f, z + 1.12f}, Y)).text("HV", .16f, ink);
            // Corrugated oil radiators on both end walls.
            for (int i = 0; i < 13; i++) k.box({s * 1.23f, -.8f + i * .092f, z + .93f}, {.34f, .022f, 1.35f}, green, .006f);
            for (float h : {.3f, 1.55f}) k.rod({s * 1.18f, -.85f, z + h}, {s * 1.18f, .35f, z + h}, .045f, green);
        }
        for (float x : {-.6f, .6f}) k.lathe({{.09f, 0}, {.09f, .1f}, {.05f, .13f}, {0, .13f}}, zinc, 16, {x, -.4f, z + 1.93f});
        for (float x : {-2.1f, 2.1f})
            for (float y : {-1.7f, 1.8f}) {
                k.lathe({{0, -.6f}, {.085f, -.6f}, {.085f, 1.05f}, {.06f, 1.1f}, {0, 1.12f}}, yellow, 20, {x, y, 0});
                k.lathe({{.0875f, .7f}, {.0875f, .85f}}, ink, 20, {x, y, 0});
            }
    }

    void build() {
        asset.asset_name = "utility_wind_turbine";
        asset.category = "structure.energy";
        start_bolts(tower, zinc);
        ground();
        mast();
        door();
        head();
        transformer();
        auto& t = asset.terrain_hint;
        t.patch_radius = 70;
        t.slope_deg = .4f;
        t.relief_amplitude = .45f;
        t.ground_material = mat_id(B::MossLichen);
        t.accent_material = mat_id(B::DryGrass);
        t.accent_radius = 0;
        t.grass_density = 1.5f;
        t.preferred_target_z = hub;
        t.preferred_camera_dist = 210 * size;
        close(286000 * hub / 80 + 940000);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    Turbine t{{out, seed, env, params}};
    t.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("utility_wind_turbine", "structure.energy",
                    "Three-blade 80 m hub-height wind turbine with bolted tower, crane pad and step-up transformer", generate)
