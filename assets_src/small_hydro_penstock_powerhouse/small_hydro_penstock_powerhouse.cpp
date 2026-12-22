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
    void girder(Vec3 a, Vec3 b, float depth, float flange, MaterialId mat) const {
        auto k = along(a, b);
        float l = length(b - a), t = .06f * depth + .003f;
        k.box({}, {l, t * .7f, depth - 2 * t}, mat, 0);
        for (float s : {-.5f, .5f}) k.box(Z * (s * (depth - t)), {l, flange, t}, mat, 0);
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

struct Powerhouse : Site {
    float len = clampf(params.get_float("length", 11), 8, 18), wide = clampf(params.get_float("width", 8), 6, 12);
    float eave = clampf(params.get_float("eave_height", 5.1f), 4.2f, 8);
    float pipe_r = clampf(params.get_float("penstock_diameter", 1.4f), .8f, 2.2f) * .5f;
    static constexpr float floor_z = .18f, plinth = 2.15f, pitch = .27f, slope = .5f;
    static constexpr float race_x = .8f, race_w = 2.0f, bed = -1.9f, level = -.62f; // Tailrace axis, half width and water
    static constexpr float bend_x = -5.6f, head_x = -17.6f, pipe_y = -1.1f, pipe_z = 1.2f;
    float west = -2.5f, east = west + len, mid = west + len * .5f, half = wide * .5f;
    float ridge = eave + half * pitch;

    PartId base = asset.register_part("Turbine hall substructure", "hydro.foundation");
    PartId wall = asset.register_part("Corrugated steel cladding", "building.wall");
    PartId roof = asset.register_part("Profiled sheet roof", "building.roof");
    PartId vent = asset.register_part("Crane bay ridge ventilator", "building.ventilation");
    PartId doors = asset.register_part("Rollup and personnel doors", "building.door");
    PartId windows = asset.register_part("Steel sash windows", "building.glass");
    PartId trim = asset.register_part("Flashings, gutters and leaders", "building.drainage");
    PartId pipe = asset.register_part("Riveted steel penstock", "hydro.penstock");
    PartId saddles = asset.register_part("Concrete saddles and anchor block", "hydro.support");
    PartId forebay = asset.register_part("Header tank and trash rack", "hydro.forebay");
    PartId race = asset.register_part("Tailrace walls and stoplog frame", "hydro.tailrace");
    PartId water = asset.register_part("Discharge water", "water.stream");
    PartId trafo = asset.register_part("Step-up transformer", "energy.transformer");
    PartId fence = asset.register_part("Transformer yard fence", "infrastructure.fence");
    PartId guard = asset.register_part("Guardrails and bollards", "infrastructure.barrier");
    PartId hill = asset.register_part("Penstock spur", "terrain.slope");
    PartId rock = asset.register_part("Riprap and boulders", "terrain.rock");
    PartId gravel = asset.register_part("Service yard", "ground.gravel");
    PartId plants = asset.register_part("Hillside grasses", "vegetation.grass");

    MaterialId siding = finish("siding_forest_green", {.083f, .125f, .1f}, .2f, .47f);
    MaterialId chalked = finish("siding_chalked", {.115f, .155f, .13f}, .23f, .58f);
    MaterialId sheetmetal = finish("roof_galvalume", {.33f, .35f, .355f}, .3f, .43f, .75f);
    MaterialId dullmetal = finish("roof_oxidized", {.24f, .25f, .25f}, .24f, .57f, .6f);
    MaterialId flash = finish("flashing_dark", {.052f, .07f, .062f}, .12f, .48f);
    MaterialId ivory = finish("door_ivory", {.47f, .46f, .41f}, .47f, .5f);
    MaterialId steel = finish("penstock_grey_green", {.128f, .15f, .137f}, .17f, .49f);
    MaterialId oxide = finish("primer_bleed", {.17f, .075f, .04f}, .19f, .72f);
    MaterialId zinc = finish("station_galvanized", {.34f, .36f, .37f}, .26f, .45f, .84f);
    MaterialId green = finish("transformer_grey", {.2f, .22f, .21f}, .24f, .44f);
    MaterialId yellow = finish("guard_yellow", {.67f, .37f, .022f}, .56f, .47f);
    MaterialId black = finish("rubber_black", {.017f, .017f, .017f}, .03f, .6f);
    MaterialId glaze = finish("porcelain_brown", {.165f, .06f, .031f}, .2f, .16f);
    // Tussocks and clods scatter the damp sheen on slopes facing the sun.
    MaterialId rough_ground(const char* name, B from) {
        auto m = asset.custom_materials.get(mat_id(from));
        m.name = name;
        m.bump_strength = 1.6f;
        m.bump_scale = 22;
        return asset.custom_materials.register_material(m);
    }
    MaterialId turf = rough_ground("spur_turf", B::MossLichen), soil = rough_ground("spur_subsoil", B::SierraSoil);
    MaterialId foam = finish("aerated_water", {.5f, .54f, .54f}, .3f, .55f);
    MaterialId concrete = slab("plant_concrete", {.262f, .252f, .226f}, .285f);
    MaterialId cast = slab("formed_concrete", {.275f, .264f, .236f}, .295f), mossy = mat_id(B::CastConcrete), old = mat_id(B::WeatheredConcrete), dark = mat_id(B::DarkInterior);

    // Porcelain bushing with alternating rain sheds and a palm terminal.
    void bushing(const Kit& k, Vec3 p, Vec3 dir, float h, float r, MaterialId glaze, MaterialId metal) {
        k.lathe({{0, -.03f}, {r * 1.5f, -.03f}, {r * 1.5f, .035f}, {r * 1.1f, .06f}, {r * 1.1f, .09f}}, metal, 20, p, dir);
        Profile s{{r, .07f}};
        int n = std::max(3, int(h / .062f));
        for (int i = 0; i < n; i++) {
            float z = .1f + (h - .1f) * i / n, step = (h - .1f) / n, out = r * (i % 2 ? 1.62f : 1.95f) * (1 - .15f * i / n);
            s.insert(s.end(), {{r * .92f, z}, {out, z + step * .3f}, {out * .97f, z + step * .45f}, {r * .92f, z + step * .8f}});
        }
        s.push_back({r * .8f, h});
        k.lathe(s, glaze, 20, p, dir);
        k.lathe({{r * .95f, h}, {r * .95f, h + .05f}, {.016f, h + .06f}, {.016f, h + .17f}, {0, h + .17f}}, metal, 16, p, dir);
    }

    // Oil-immersed step-up unit. Low-voltage gear faces +y.
    void oil_transformer(const Kit& k, MaterialId paint, MaterialId metal, MaterialId glaze, MaterialId dark) {
        for (float x : {-.75f, .75f}) k.box({x, 0, .07f}, {.16f, 1.7f, .14f}, dark, .004f);
        k.box({0, 0, .98f}, {2.3f, 1.06f, 1.68f}, paint, .025f);
        k.box({0, 0, 1.845f}, {2.46f, 1.22f, .035f}, paint, .006f);
        k.box({0, 0, 1.81f}, {2.46f, 1.22f, .028f}, paint, .006f);
        for (int i = 0; i < 15; i++)
            for (float s : {-1.f, 1.f}) bolt(k, {-1.12f + .16f * i, s * .57f, 1.863f}, Z, .013f);
        for (float s : {-1.f, 1.f}) {
            for (float x : {-.95f, -.32f, .32f, .95f}) k.box({x, s * .545f, .98f}, {.07f, .06f, 1.6f}, paint, .004f);
            // Pressed-steel radiator elements hang between two oil headers.
            float x0 = s * 1.17f;
            for (float z : {.42f, 1.6f}) {
                k.rod({x0 + s * .23f, -.52f, z}, {x0 + s * .23f, .52f, z}, .042f, paint, 14);
                for (float y : {-.32f, .32f}) k.rod({x0 - s * .03f, y, z}, {x0 + s * .23f, y, z}, .04f, paint, 14);
            }
            for (int i = 0; i < 13; i++) k.box({x0 + s * .24f, -.52f + i * .0867f, 1.01f}, {.4f, .02f, 1.36f}, paint, .007f);
        }
        // Conservator with sight glass and breather pipe.
        k.lathe({{0, -.86f}, {.18f, -.85f}, {.245f, -.81f}, {.255f, -.78f}, {.255f, .78f}, {.245f, .81f}, {.18f, .85f}, {0, .86f}}, paint, 32,
                {0, -.42f, 2.48f}, X);
        for (float x : {-.55f, .55f}) k.box({x, -.42f, 2.06f}, {.08f, .24f, .42f}, paint, .004f);
        k.pipe({{.2f, -.42f, 2.26f}, {.2f, -.42f, 2.05f}, {.2f, -.2f, 2.02f}, {.2f, -.2f, 1.86f}}, .032f, paint, .07f, 10);
        k.pipe({{.8f, -.42f, 2.7f}, {.8f, -.42f, 2.82f}, {.8f, -.68f, 2.82f}, {.8f, -.68f, 1.2f}}, .014f, paint, .06f, 8);
        k.lathe({{0, 0}, {.05f, 0}, {.05f, .22f}, {0, .22f}}, dark, 14, {.8f, -.68f, 1});
        k.lathe({{.09f, 0}, {.09f, .012f}, {0, .012f}}, dark, 20, {-.865f, -.42f, 2.48f}, -X);
        for (int i = 0; i < 3; i++) {
            float x = (i - 1) * .62f;
            bushing(k, {x, .02f, 1.87f}, {(i - 1) * .14f, .1f, 1}, .84f, .062f, glaze, metal);
            bushing(k, {x * .55f, .4f, 1.87f}, {0, .12f, 1}, .26f, .045f, glaze, metal);
        }
        k.box({.62f, .72f, 1.05f}, {.62f, .3f, .95f}, paint, .012f);
        k.box({.62f, .875f, 1.05f}, {.56f, .014f, .89f}, paint, .005f);
        k.box({-.45f, .59f, 1.25f}, {.26f, .012f, .2f}, metal, 0);
        k.lathe({{.075f, 0}, {.075f, .05f}, {0, .05f}}, metal, 20, {-.1f, .575f, 1.45f}, Y);
        k.lathe({{0, 0}, {.05f, 0}, {.05f, .1f}, {.08f, .1f}, {.08f, .125f}, {0, .125f}}, dark, 16, {-.95f, .57f, .28f}, Y);
    }
    float axis(float x) const {
        return pipe_z + slope * std::max(0.f, bend_x - x);
    }
    // Rock spur carrying the penstock bench, falling away behind the intake.
    float height(float x, float y) const {
        float along = std::max(0.f, axis(std::max(x, head_x - 1.2f)) - pipe_z - .32f);
        float dx = std::max(0.f, head_x - 3.4f - x), dy = y - pipe_y;
        // Gullies and shoulders break up the contour around the bench line.
        float d = length(Vec2{dx, dy}), warp = 2.6f * gradient_noise({x * .17f, y * .17f, 3}) + 1.1f * gradient_noise({x * .43f, y * .43f, 9});
        float h = along * (1 - smoothstep(2.5f, 12.2f, d + warp * smoothstep(2.6f, 5.5f, d)));
        float rough = .9f * fbm({x * .27f, y * .27f, 7}, 4) + .22f * gradient_noise({x * 1.3f, y * 1.3f, 1}) + .07f * gradient_noise({x * 3.1f, y * 3.1f, 2});
        return h + rough * smoothstep(.1f, 2.6f, h) * smoothstep(2.4f, 4.4f, d);
    }
    // Lined outlet, scour pool, then a bend into the receiving stream.
    struct Trench {
        Vec2 c, half;
        float turn, blend;
    };
    std::array<Trench, 4> trenches{{{{race_x, 8.1f}, {race_w, 4.4f}, 0, .5f},
                                    {{race_x + .5f, 15.6f}, {2.9f, 1.5f}, .16f, 2.7f},
                                    {{race_x + 4.2f, 18.6f}, {3.4f, .8f}, .62f, 2.2f},
                                    {{race_x + 9.6f, 21.2f}, {3.8f, .4f}, .3f, 1.9f}}};
    float bank(float x, float y) const {
        auto carve = [&](const Trench& t) {
            Vec2 p{x - t.c.x, y - t.c.y}, u{std::cos(t.turn), std::sin(t.turn)};
            Vec2 q{std::abs(dot(p, u)) - t.half.x, std::abs(p.y * u.x - p.x * u.y) - t.half.y};
            return bed * (1 - smoothstep(0, t.blend, length(Vec2{std::max(q.x, 0.f), std::max(q.y, 0.f)})));
        };
        float z = 0;
        for (auto& t : trenches) z = std::min(z, carve(t));
        return z;
    }

    void age(Mesh& m, uint64_t key, float streak, Vec3 stretch = {5, 5, .35f}) {
        Rng r(seed.child("age", key));
        Vec3 shift = r.unit_sphere() * 47;
        for (size_t i = 0; i < m.positions.size(); i++) {
            Vec3 p = m.positions[i];
            float run = gradient_noise(shift + p * stretch), wash = fbm(shift + p * .7f, 3);
            m.attrs[i].drip_factor = saturate(wear * (streak + 1.3f * run));
            m.attrs[i].wear = saturate(wear * streak * (.6f + 1.3f * wash));
            m.attrs[i].color_jitter = .34f * run + .3f * wash;
        }
    }

    // Trapezoid-rolled sheet in the local xz plane, facing +y. The top edge
    // follows the supplied roofline so gable sheets are cut to the rake.
    template <class F> void cladding(const Kit& k, float x0, float x1, float lo, F top, uint64_t key) {
        int n = std::max(1, int(std::lround((x1 - x0) / 1.02f)));
        for (int i = 0; i < n; i++) {
            Rng r(seed.child("sheet", key * 64 + i));
            float a = lerpf(x0, x1, float(i) / n), b = lerpf(x0, x1, float(i + 1) / n), w = b - a;
            int waves = std::max(1, int(std::lround(w / .17f)));
            Mesh m = geom_ops::make_corrugated_sheet(w, 1, .015f, w / waves, .0012f, waves * 10, 9, r.chance(.3f * wear) ? chalked : siding, k.part);
            for (auto& p : m.positions) {
                float x = (a + b) * .5f + p.x, wave = std::sin(kTwoPi * p.x * waves / w);
                float rib = .017f * (2 * smoothstep(-.35f, .45f, wave) - 1);
                p = {x, rib + p.z - .015f * wave, lerpf(lo, top(x), p.y + .5f)};
            }
            for (size_t t = 0; t < m.indices.size(); t += 3) std::swap(m.indices[t + 1], m.indices[t + 2]);
            geom_ops::compute_normals(m);
            geom_ops::compute_tangents(m);
            age(m, key * 64 + i, .35f);
            k.add(m, {}, r.range(-.22f, .22f));
            for (float x = a + w / waves * .25f; x < b; x += 2 * w / waves)
                for (float z = lo + .12f; z < top(x) - .1f; z += 1.35f) bolt(k, {x, .018f, z}, Y, .0085f);
        }
    }

    struct Opening { float x0, x1, z0, z1; };

    template <class F> void elevation(const char* name, const Mat4& face, float w, std::vector<Opening> holes, F top, uint64_t key) {
        auto k = group(name, wall, face);
        std::vector<float> cuts{-w * .5f, w * .5f};
        for (auto& o : holes) cuts.insert(cuts.end(), {o.x0, o.x1});
        std::sort(cuts.begin(), cuts.end());
        for (size_t i = 0; i + 1 < cuts.size(); i++) {
            float a = cuts[i], b = cuts[i + 1], c = (a + b) * .5f;
            if (b - a < .01f) continue;
            float lo = -.9f, hi = -.9f;
            for (auto& o : holes)
                if (c > o.x0 && c < o.x1) lo = o.z0, hi = o.z1;
            auto solid = [&](float z0, float z1) {
                if (z1 - z0 > .02f) k.as(base).box({c, -.14f, (z0 + z1) * .5f}, {b - a, .34f, z1 - z0}, cast, .006f);
            };
            solid(-.9f, std::min(lo, plinth));
            solid(std::max(-.9f, hi), plinth);
            auto flat = [&](float z) { return [z](float) { return z; }; };
            if (hi > plinth) {
                if (lo > plinth) cladding(k, a, b, plinth, flat(lo), key * 8 + i);
                cladding(k, a, b, hi, top, key * 8 + i + 4);
            } else cladding(k, a, b, plinth, top, key * 8 + i);
        }
        // Formwork lifts, tie holes and the drip flashing at the change of wall.
        auto f = k.as(base);
        for (float z : {.75f, 1.45f}) {
            bool clear = true;
            for (float x = -w * .5f + .6f; x < w * .5f - .3f; x += 1.2f) {
                clear = true;
                for (auto& o : holes) clear &= x < o.x0 - .1f || x > o.x1 + .1f || z > o.z1 || z < o.z0;
                if (clear) f.lathe({{.018f, 0}, {.018f, .003f}, {0, .003f}}, dark, 12, {x, .03f, z}, Y);
            }
        }
        float from = -w * .5f;
        std::sort(holes.begin(), holes.end(), [](auto& a, auto& b) { return a.x0 < b.x0; });
        holes.push_back({w * .5f, w * .5f, 0, 9});
        for (auto& o : holes) {
            if (o.z0 > plinth - .1f || o.z1 < plinth) continue;
            if (o.x0 - from > .05f) k.as(trim).box({(from + o.x0) * .5f, .045f, plinth}, {o.x0 - from, .09f, .035f}, flash, .004f);
            from = o.x1;
        }
    }

    void window(const Kit& k, const Opening& o) {
        float w = o.x1 - o.x0, h = o.z1 - o.z0, cx = (o.x0 + o.x1) * .5f, cz = (o.z0 + o.z1) * .5f;
        k.box({cx, -.42f, cz}, {w + .1f, .03f, h + .1f}, dark, 0);
        k.box({cx, -.06f, cz}, {w - .06f, .006f, h - .06f}, mat_id(B::ArchitecturalGlass), 0);
        for (float s : {-.5f, .5f}) {
            k.box({cx + s * (w - .05f), -.04f, cz}, {.06f, .16f, h}, flash, .004f);
            k.box({cx, -.04f, cz + s * (h - .05f)}, {w, .16f, .06f}, flash, .004f);
        }
        for (int i = 1; i < 4; i++) k.box({o.x0 + w * i / 4, -.045f, cz}, {.028f, .04f, h - .08f}, flash, 0);
        k.box({cx, -.045f, cz + .06f}, {w - .08f, .04f, .028f}, flash, 0);
        k.box({cx, .06f, o.z0 - .025f}, {w + .16f, .2f, .05f}, flash, .006f);
        k.box({cx, .06f, o.z1 + .03f}, {w + .16f, .16f, .03f}, flash, .004f);
    }

    void hall() {
        auto b = group("Mat and draft tube block", base);
        b.box({mid, 0, -.62f}, {len + .25f, wide + .25f, 1.55f}, old, .02f);
        b.box({race_x, half - .55f, -1.35f}, {2 * race_w + .7f, 1.6f, 2.5f}, old, .015f);
        // Local x points right along each elevation as seen from outside.
        Mat4 north = at({mid, half, 0}) * Mat4::from_basis(X * -1, Y, Z, {}), south = at({mid, -half, 0}) * Mat4::rotation_z(0);
        // Mirrored basis on the north face would flip lettering; signage there uses facing().
        float door = east - 2.35f;
        auto flipped = [&](float x) { return mid - x; };
        std::vector<Opening> front{{flipped(door + 1.6f), flipped(door - 1.6f), floor_z, 3.75f},
                                   {flipped(2.75f), flipped(-1.15f), 2.75f, 4.05f}};
        auto level_top = [this](float) { return eave; };
        elevation("Tailrace elevation", north, len, front, level_top, 1);
        std::vector<Opening> rear{{-3.6f, -1.2f, 2.75f, 4.05f}, {1.2f, 3.6f, 2.75f, 4.05f}};
        Mat4 back = south * Mat4::from_basis(X, Y * -1, Z, {});
        elevation("Uphill elevation", back, len, rear, level_top, 2);
        auto rake = [this](float x) { return eave + pitch * (half - std::abs(x)) - .02f; };
        Mat4 gable_e = Mat4::from_basis(Y, X, Z, {east, 0, 0}), gable_w = Mat4::from_basis(Y, X * -1, Z, {west, 0, 0});
        std::vector<Opening> side{{1.35f, 2.4f, floor_z, 2.32f}};
        elevation("Transformer gable", gable_e, wide, side, rake, 3);
        elevation("Penstock gable", gable_w, wide, {}, rake, 4);

        auto w = group("Steel sash", windows, north);
        window(w, front[1]);
        auto r = group("Rear sash", windows, back);
        for (auto& o : rear) window(r, o);

        // Interlocking curtain slats run in deep guides below a barrel hood.
        auto d = group("Rollup door", doors, at({door, half, 0}));
        Rng rng(seed.child("door"));
        for (int i = 0; i < 44; i++) {
            float z = floor_z + .05f + i * .0815f, dent = i > 5 && i < 17 ? -.012f * rng.uniform() : 0;
            if (z > 3.72f) break;
            Mesh m = geom_ops::make_beveled_box({1.56f, .018f, .0385f}, .014f, ivory, doors);
            d.add(m, at({0, -.12f + dent, z}), rng.range(-.13f, .06f) - (i < 5 ? .3f * wear : 0));
        }
        d.box({0, -.11f, floor_z + .02f}, {3.14f, .06f, .09f}, zinc, .006f);
        for (float s : {-1.f, 1.f}) {
            d.box({s * 1.6f, .0f, 1.96f}, {.13f, .3f, 3.6f}, flash, .008f);
            d.as(guard).lathe({{0, -.7f}, {.09f, -.7f}, {.09f, 1.02f}, {.06f, 1.08f}, {0, 1.1f}}, yellow, 22, {s * 1.95f, .55f, 0});
            for (float z : {.45f, .75f}) d.as(guard).lathe({{.0915f, z}, {.0915f, z + .13f}}, black, 22, {s * 1.95f, .55f, 0});
        }
        d.box({0, .13f, 3.97f}, {3.5f, .42f, .46f}, flash, .05f);
        d.box({0, .55f, -.12f}, {3.7f, 1.35f, .5f}, concrete, .03f);
        for (float x : {-2.4f}) {
            d.box({x, .1f, 3.35f}, {.2f, .22f, .14f}, zinc, .02f);
            d.box({x, .16f, 3.27f}, {.16f, .14f, .01f}, ivory, 0);
        }
        d.in(facing({-3.05f, .055f, 1.72f}, Y)).box({}, {.52f, .36f, .012f}, yellow, .003f);
        d.in(facing({-3.05f, .0625f, 1.72f}, Y)).text("DANGER", .1f, black);

        auto p = group("Personnel door", doors, gable_e);
        p.box({1.875f, -.1f, 1.24f}, {.98f, .05f, 2.1f}, flash, .008f);
        p.box({1.875f, -.069f, 1.66f}, {.42f, .012f, .55f}, black, 0);
        for (float x : {1.36f, 2.39f}) p.box({x, -.05f, 1.25f}, {.07f, .24f, 2.18f}, zinc, .005f);
        p.box({1.875f, -.05f, 2.31f}, {1.1f, .24f, .07f}, zinc, .005f);
        p.rod({2.22f, .0f, 1.12f}, {2.09f, .0f, 1.12f}, .012f, zinc);
        p.box({1.875f, .5f, -.03f}, {1.5f, 1.1f, .4f}, concrete, .025f);
        p.box({1.875f, .4f, 2.62f}, {1.35f, .85f, .035f}, flash, .008f);
        // Generator cooling louvres and exterior cabinets.
        for (float x : {-2.4f, -.6f}) {
            p.as(vent).box({x, .0f, 3.55f}, {1.25f, .1f, 1.05f}, flash, .006f);
            for (int i = 0; i < 11; i++) p.as(vent).in(at({x, .06f, 3.12f + .086f * i}) * Mat4::rotation_x(-.6f)).box({}, {1.12f, .09f, .004f}, zinc, 0);
        }
        p.box({-1.2f, .16f, 1.25f}, {.8f, .28f, 1.05f}, zinc, .012f);
        p.box({-1.2f, .307f, 1.25f}, {.74f, .012f, .98f}, zinc, .005f);
        for (float x : {-1.4f, -1.2f, -1.0f}) p.rod({x, .16f, -.3f}, {x, .16f, .73f}, .03f, zinc, 12);
    }

    void covering() {
        auto k = group("Roof sheets", roof);
        float over = .48f, run = (half + over) * std::sqrt(1 + pitch * pitch), tilt = std::atan(pitch);
        int n = int(std::lround((len + 2 * .42f) / 1.01f));
        float w = (len + .84f) / n;
        for (float s : {-1.f, 1.f})
            for (int i = 0; i < n; i++) {
                Rng r(seed.child("roof", 2 * i + (s > 0)));
                Mat4 f = Mat4::from_basis(X * -s, Vec3{0, -s * std::cos(tilt), std::sin(tilt)}, Vec3{0, s * std::sin(tilt), std::cos(tilt)},
                                          {west - .42f + (i + .5f) * w, s * (half + over), ridge - pitch * (half + over) + .05f});
                int waves = int(std::lround(w / .125f));
                Mesh m = geom_ops::make_corrugated_sheet(w + .012f, run, .011f, w / waves, .0012f, waves * 8, 16, r.chance(.32f * wear) ? dullmetal : sheetmetal, roof);
                age(m, 700 + 2 * i + (s > 0), .45f, {6, .5f, 1});
                for (auto& p : m.positions) p.z += env.snow_load * .05f * smoothstep(-run * .5f, -run * .5f + .4f, p.y);
                geom_ops::compute_normals(m);
                k.add(m, f * at({0, run * .5f, .003f * (i % 2)}), r.range(-.3f, .3f));
                auto q = k.in(f);
                q.box({w * .5f, run * .5f, .012f}, {.03f, run, .035f}, sheetmetal, .006f, r.range(-.3f, .1f));
                for (float y = .25f; y < run; y += 1.15f)
                    for (int j = 0; j < waves; j += 2) bolt(q, {(j + .25f) * w / waves - w * .5f, y, .013f}, Z, .0085f);
            }
        auto t = k.as(trim);
        for (float s : {-1.f, 1.f}) {
            float y = s * (half + over), z = ridge - pitch * (half + over);
            t.bar({west - .44f, s * .17f, ridge + .042f}, {east + .44f, s * .17f, ridge + .042f}, .36f, .012f, flash);
            // Open half-round gutter and wall-strapped leaders.
            Profile half_round;
            for (int i = 0; i <= 10; i++) half_round.push_back({.075f * std::cos(kPi + kPi * i / 10), .075f * std::sin(kPi + kPi * i / 10)});
            std::vector<Path> rings(2);
            for (Vec2 p : half_round) {
                rings[0].push_back({west - .44f, y + s * .06f + p.x, z + .02f + p.y});
                rings[1].push_back({east + .44f, y + s * .06f + p.x, z + .02f + p.y});
            }
            Mesh g = loft(rings, false, flash, trim);
            g.double_sided = true;
            t.add(g);
            t.bar({west - .4f, y - s * .03f, z - .07f}, {east + .4f, y - s * .03f, z - .07f}, .03f, .2f, flash);
            for (float x : {west + .12f, east - .12f})
                t.pipe({{x, y + s * .05f, z - .04f}, {x, y + s * .05f, z - .2f}, {x, s * (half + .09f), z - .55f}, {x, s * (half + .09f), .3f}, {x, s * (half + .32f), .16f}}, .042f, flash, .12f, 12);
            for (float x : {west - .42f, east + .42f}) t.bar({x, y, z - .02f}, {x, 0, ridge - .02f}, .035f, .22f, flash);
        }
        t.rod({west - .44f, 0, ridge + .06f}, {east + .44f, 0, ridge + .06f}, .055f, flash, 14);

        // Raised monitor above the bridge crane gives the overhead signature.
        auto v = group("Crane bay monitor", vent, at({mid + .9f, 0, ridge}));
        constexpr float l = 4.6f, w2 = .78f, h = .78f;
        for (float s : {-1.f, 1.f}) {
            v.box({0, s * w2, .0f}, {l, .05f, .52f}, flash, .004f);
            for (int i = 0; i < 6; i++) v.in(at({0, s * (w2 + .02f), .28f + .078f * i}) * Mat4::rotation_x(-s * .65f)).box({}, {l - .1f, .1f, .005f}, zinc, 0);
            for (int i = 0; i <= 5; i++) v.box({(i / 5.f - .5f) * (l - .06f), s * w2, .45f}, {.05f, .06f, h - .1f}, flash, 0);
            v.box({s * l * .5f, 0, .3f}, {.04f, 2 * w2, h + .12f}, siding, 0);
            Mat4 cap = at({0, s * .52f, h + .02f}) * Mat4::rotation_x(-s * .22f);
            Mesh m = geom_ops::make_corrugated_sheet(l + .36f, 1.08f, .009f, .125f, .0012f, 240, 3, sheetmetal, vent);
            age(m, 800 + int(s), .6f, {6, .5f, 1});
            v.add(m, cap);
        }
        v.box({0, 0, h - .22f}, {l - .1f, 1.45f, .02f}, dark, 0);
        v.rod({-l * .5f - .19f, 0, h + .135f}, {l * .5f + .19f, 0, h + .135f}, .05f, sheetmetal, 12);
        for (float x : {west + 1.35f, east - .95f}) {
            float y = -1.75f, z = ridge + pitch * y;
            auto c = group("Turbine ventilator", vent, at({x, y, z}));
            c.lathe({{.32f, -.15f}, {.23f, .16f}, {.23f, .34f}}, zinc, 28);
            c.lathe({{.0f, .3f}, {.2f, .32f}, {.2f, .7f}, {0, .72f}}, dark, 20);
            for (int i = 0; i < 20; i++) {
                float a = kTwoPi * i / 20;
                Path blade;
                for (int j = 0; j <= 6; j++) {
                    float u = j / 6.f;
                    blade.push_back(radial(a + .5f * u, .2f + .12f * std::sin(kPi * u), .32f + .4f * u));
                }
                for (int j = 0; j < 6; j++) c.bar(blade[j], blade[j + 1], .05f, .006f, zinc);
            }
            c.lathe({{.24f, .7f}, {.2f, .75f}, {0, .79f}}, zinc, 24);
        }
    }

    void penstock() {
        Path route = fillet({{west + .3f, pipe_y, pipe_z}, {bend_x, pipe_y, pipe_z}, {head_x - .2f, pipe_y, axis(head_x - .2f)}}, 3.2f, 10);
        std::vector<float> s{0};
        Path fine{route[0]};
        for (size_t i = 0; i + 1 < route.size(); i++) {
            int n = std::max(1, int(length(route[i + 1] - route[i]) / .3f));
            for (int j = 1; j <= n; j++) {
                fine.push_back(lerp(route[i], route[i + 1], float(j) / n));
                s.push_back(s.back() + length(route[i + 1] - route[i]) / n);
            }
        }
        auto k = group("Penstock shell", pipe);
        Mesh m = tube(fine, pipe_r, 56, steel, pipe);
        Vec3 shift = Rng(seed.child("rust")).unit_sphere() * 33;
        age(m, 900, .45f, {2.2f, 5, 1.1f});
        for (size_t i = 0; i < m.triangle_count(); i++) {
            Vec3 p = m.positions[m.indices[3 * i]];
            float corrosion = fbm(shift + p * Vec3{1.1f, 2.6f, 1.8f}, 4) - .16f * m.normals[m.indices[3 * i]].z;
            m.face_materials.push_back(corrosion > .62f - .38f * wear ? (corrosion > .75f - .38f * wear ? mat_id(B::RustedSteel) : oxide) : steel);
        }
        k.add(m);
        auto locate = [&](float d) {
            size_t i = std::clamp<size_t>(std::upper_bound(s.begin(), s.end(), d) - s.begin(), 1, s.size() - 1);
            Vec3 u = normalize(fine[i] - fine[i - 1]);
            return std::pair{fine[i - 1] + u * (d - s[i - 1]), u};
        };
        // Lapped courses carry paired rivet rows. Heavy collars are the gland
        // joints that accept thermal movement between the fixed supports.
        int joint = 0;
        for (float d = 1.15f; d < s.back() - .4f; d += 1.52f, joint++) {
            auto [c, u] = locate(d);
            bool gland = joint == 4 || joint == 8;
            k.lathe({{pipe_r, -.1f}, {pipe_r + .013f, -.098f}, {pipe_r + .013f, .098f}, {pipe_r, .1f}}, steel, 56, c, u, -.18f);
            for (float side : {-.055f, .055f}) {
                auto f = Basis::from_normal(u);
                for (int i = 0; i < 52; i++) {
                    Vec3 q = radial(kTwoPi * (i + (side > 0) * .5f) / 52), n = f.tangent * q.x + f.bitangent * q.y;
                    rivets.add(axial(c + u * side + n * (pipe_r + .012f), n) * Mat4::scale(.0175f));
                }
            }
            if (!gland) continue;
            for (float side : {-.24f, .24f}) {
                k.lathe({{pipe_r, -.025f}, {pipe_r + .17f, -.025f}, {pipe_r + .17f, .025f}, {pipe_r, .025f}}, steel, 56, c + u * side, u);
                bolt_circle(k, c + u * (side + (side > 0 ? .025f : -.025f)), side > 0 ? u : -u, pipe_r + .12f, 28, .019f);
            }
            k.lathe({{pipe_r + .05f, -.22f}, {pipe_r + .06f, -.2f}, {pipe_r + .06f, .2f}, {pipe_r + .05f, .22f}}, oxide, 56, c, u);
            auto f = Basis::from_normal(u);
            for (int i = 0; i < 14; i++) {
                Vec3 q = radial(kTwoPi * i / 14, pipe_r + .12f), n = f.tangent * q.x + f.bitangent * q.y;
                k.rod(c + n - u * .3f, c + n + u * .3f, .013f, zinc, 8);
            }
        }
        // Wall thimble and embedded thrust block at the vertical bend.
        k.lathe({{pipe_r, -.03f}, {pipe_r + .28f, -.03f}, {pipe_r + .28f, .03f}, {pipe_r, .04f}}, steel, 48, {west - .05f, pipe_y, pipe_z}, -X);
        bolt_circle(k, {west - .08f, pipe_y, pipe_z}, -X, pipe_r + .19f, 24, .022f);
        auto a = group("Anchor and saddles", saddles);
        a.box({bend_x - .1f, pipe_y, .55f}, {2.5f, 2.7f, 3.3f}, cast, .06f);
        a.box({bend_x - .1f, pipe_y, .2f}, {3.1f, 3.3f, 1.1f}, old, .05f);
        for (float x : {-8.6f, -11.4f, -14.2f, -16.6f}) {
            float z = axis(x), g = height(x, pipe_y);
            Vec3 u = normalize(Vec3{-1, 0, slope});
            // Splayed bearing block shaped to the lower third of the shell.
            Mesh b = geom_ops::make_beveled_box({.36f, 1.12f, (z - .22f - g + 1.2f) * .5f}, .035f, cast, saddles);
            for (auto& p : b.positions) {
                if (p.z < 0) p.x *= 1.35f, p.y *= 1.14f;
                else p.z -= slope * p.x;
            }
            geom_ops::compute_normals(b);
            geom_ops::compute_tangents(b);
            a.add(b, at({x, pipe_y, (z - .22f + g - 1.2f) * .5f}));
            a.lathe({{pipe_r, -.11f}, {pipe_r + .02f, -.108f}, {pipe_r + .02f, .108f}, {pipe_r, .11f}}, zinc, 48, {x, pipe_y, z}, u);
            for (float side : {-1.f, 1.f}) {
                a.box({x, pipe_y + side * (pipe_r + .13f), z - .16f}, {.24f, .22f, .025f}, zinc, .003f);
                a.box({x, pipe_y + side * (pipe_r + .035f), z - .06f}, {.24f, .03f, .22f}, zinc, 0);
                bolt(a, {x, pipe_y + side * (pipe_r + .17f), z - .145f}, Z, .024f);
            }
        }
        // Inspection steps follow the bench on the downhill side.
        auto t = group("Inspection steps", saddles);
        auto g = group("Bench handrail", guard);
        float y = pipe_y + 1.72f;
        Path posts;
        for (float x = -6.9f; x > head_x + .6f; x -= .36f) {
            Rng r(seed.child("step", int(-x * 100)));
            float lift = r.range(-.012f, .012f), turn = r.normal(0, .02f);
            t.in(at({x, y, height(x, y) + .02f + lift}) * Mat4::rotation_z(turn)).box({}, {.34f, .86f, .24f}, old, .018f, r.range(-.3f, .3f));
        }
        for (int i = 0; i <= 6; i++) {
            float x = lerpf(-6.9f, head_x + .7f, i / 6.f);
            posts.push_back({x, y + .52f, height(x, y + .52f) - .2f});
        }
        for (size_t i = 0; i < posts.size(); i++) {
            g.rod(posts[i], posts[i] + Z * 1.25f, .024f, yellow);
            if (i)
                for (float h : {.75f, 1.23f}) g.rod(posts[i - 1] + Z * h, posts[i] + Z * h, .021f, yellow);
        }
    }

    void header_tank() {
        float z = axis(head_x), lo = z - 2.6f, hi = z + 1.55f, cx = head_x - 1.9f;
        auto k = group("Header tank", forebay, at({cx, pipe_y, 0}));
        for (float s : {-1.f, 1.f}) {
            k.box({0, s * 1.95f, (lo + hi) * .5f}, {3.9f, .3f, hi - lo}, cast, .025f);
            k.box({s * 1.8f, 0, (lo + hi) * .5f}, {.3f, 3.7f, hi - lo}, cast, .025f);
            k.box({0, s * 1.95f, hi - .02f}, {4.1f, .42f, .16f}, old, .025f);
        }
        k.box({0, 0, hi - .42f}, {3.4f, 3.65f, .06f}, mat_id(B::ShallowWater), 0);
        k.box({0, 0, hi - 1.7f}, {3.4f, 3.65f, .1f}, mat_id(B::ConcreteDampAlgae), 0);
        for (int i = 0; i <= 34; i++) k.bar({.1f, (i / 34.f - .5f) * 3.5f, hi - 1.6f}, {.75f, (i / 34.f - .5f) * 3.5f, hi + .05f}, .01f, .07f, mat_id(B::RustedSteel));
        k.grating({1.32f, 0, hi + .04f}, .8f, 3.7f, zinc);
        k.as(guard).railing({{-1.95f, -2.02f, hi + .06f}, {1.95f, -2.02f, hi + .06f}, {1.95f, 2.02f, hi + .06f}, {-1.95f, 2.02f, hi + .06f}, {-1.95f, -2.02f, hi + .06f}}, yellow, 1.05f, false);
        // Rising-stem headgate over the penstock bellmouth.
        for (float y : {-.75f, .75f}) k.box({1.68f, y, hi + .85f}, {.12f, .12f, 1.7f}, zinc, .004f);
        k.box({1.68f, 0, hi + 1.68f}, {.2f, 1.74f, .16f}, zinc, .006f);
        k.rod({1.68f, 0, hi - .4f}, {1.68f, 0, hi + 2.35f}, .03f, zinc, 12);
        k.lathe({{0, 0}, {.16f, 0}, {.16f, .28f}, {.08f, .32f}, {0, .32f}}, flash, 20, {1.68f, 0, hi + 1.76f});
        Path wheel;
        for (int i = 0; i <= 24; i++) {
            Vec3 p = radial(kTwoPi * i / 24, .3f);
            wheel.push_back({1.68f + p.x, p.y, hi + 2.02f});
        }
        k.pipe(wheel, .017f, yellow, 0, 8);
        for (int i = 0; i < 3; i++) k.rod({1.68f - .3f * std::cos(kPi * i / 3), -.3f * std::sin(kPi * i / 3), hi + 2.02f}, {1.68f + .3f * std::cos(kPi * i / 3), .3f * std::sin(kPi * i / 3), hi + 2.02f}, .013f, yellow, 8);
        k.as(pipe).pipe({{2.35f, 0, z + pipe_r - .2f}, {2.35f, 0, z + 3.2f}, {2.35f, .4f, z + 3.2f}, {2.35f, .4f, z + 2.9f}}, .11f, steel, .18f, 18);
    }

    void tailrace() {
        auto k = group("Tailrace retaining walls", race);
        for (float s : {-1.f, 1.f}) {
            float x = race_x + s * (race_w + .18f);
            k.box({x, half + 2.65f, -.95f}, {.36f, 5.4f, 2.7f}, mossy, .025f);
            k.box({x, half + 2.65f, .39f}, {.46f, 5.5f, .1f}, old, .02f);
            // Splayed wing walls step down to the natural bank.
            Vec3 a{x, half + 5.3f, 0}, b{x + s * 2.3f, half + 7.5f, 0};
            for (int i = 0; i < 3; i++) {
                Vec3 p = lerp(a, b, (i + .5f) / 3);
                float top = .4f - .32f * i;
                k.in(at({p.x, p.y, (top - 2.3f) * .5f}) * Mat4::rotation_z(std::atan2(b.y - a.y, b.x - a.x))).box({}, {length(b - a) / 3 + .02f, .34f, top + 2.3f}, mossy, .02f);
            }
            k.as(guard).railing({{x, half + .15f, .44f}, {x, half + 5.25f, .44f}}, yellow, 1.05f, false);
        }
        // Twin draft-tube mouths remain dark below the waterline soffit.
        for (float s : {-1.f, 1.f}) {
            k.box({race_x + s * .98f, half + .262f, -.95f}, {1.62f, .02f, 1.5f}, dark, 0);
            k.box({race_x + s * 1.86f, half + .31f, -.75f}, {.22f, .3f, 2.3f}, cast, .02f);
        }
        k.box({race_x, half + .31f, -.75f}, {.32f, .3f, 2.3f}, cast, .02f);
        k.box({race_x, half + .31f, .08f}, {2 * race_w, .32f, .62f}, cast, .02f);
        for (float x : {-1.9f, -.1f, .1f, 1.9f}) k.box({race_x + x, half + .5f, .0f}, {.06f, .09f, 2.2f}, zinc, 0);
        // Stoplog frame with a chain hoist over the outlet.
        for (float s : {-1.f, 1.f}) k.girder({race_x + s * (race_w + .18f), half + .75f, .4f}, {race_x + s * (race_w + .18f), half + .75f, 2.35f}, .16f, .12f, yellow);
        k.girder({race_x - race_w - .45f, half + .75f, 2.45f}, {race_x + race_w + .45f, half + .75f, 2.45f}, .24f, .13f, yellow);
        k.box({race_x + .6f, half + .75f, 2.22f}, {.3f, .18f, .24f}, zinc, .02f);
        k.rod({race_x + .6f, half + .75f, .5f}, {race_x + .6f, half + .75f, 2.1f}, .008f, zinc, 6);

        // Surging boils near the outlets flatten into a slow downstream pool.
        Mesh m;
        m.name = "Tailwater";
        m.default_material = mat_id(B::ShallowWater);
        m.default_part = water;
        // Rows tighten toward the outlets, where the foam lace is finest.
        constexpr int nx = 165, ny = 240;
        constexpr float x0 = -5.6f, x1 = 17.4f, y1 = 25;
        std::vector<float> depth;
        for (int j = 0; j <= ny; j++)
            for (int i = 0; i <= nx; i++) {
                float v = std::pow(float(j) / ny, 1.75f), y = half + .1f + v * (y1 - half);
                float calm = std::exp(-v * 7), inner = race_x + (2.f * i / nx - 1) * (race_w + .02f);
                float x = lerpf(inner, lerpf(x0, x1, float(i) / nx), smoothstep(half + 5.2f, half + 7.4f, y));
                float boil = gradient_noise({x * 2.4f, y * 2, 5}) + .5f * gradient_noise({x * 6.5f, y * 5, 2});
                m.positions.push_back({x, y, level + .075f * calm * boil + .009f * gradient_noise({x * 1.4f, y * 3.4f, 8})});
                m.uvs.push_back({x, y});
                depth.push_back(level - bank(x, y));
                if (!i || !j) continue;
                uint32_t c = j * (nx + 1) + i, b = c - nx - 1;
                if (std::max({depth[c], depth[c - 1], depth[b], depth[b - 1]}) < -.3f) continue;
                m.indices.insert(m.indices.end(), {b - 1, b, c, b - 1, c, c - 1});
                float lace = std::abs(gradient_noise({x * 2.3f + .4f * boil, y * 1.4f, 4})) + .42f * std::abs(gradient_noise({x * 8, y * 5, 6}));
                bool white = lace < .13f * smoothstep(half + 5.5f, half + .4f, y) - .015f;
                m.face_materials.insert(m.face_materials.end(), 2, white ? foam : m.default_material);
            }
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);
        stock.push_back(std::move(m));
    }

    void switchyard() {
        Vec3 c{east + 4.4f, -1.4f, 0};
        auto k = group("Oil containment pad", base, at(c));
        k.box({0, 0, -.18f}, {4.4f, 3.9f, .64f}, concrete, .02f);
        for (float s : {-1.f, 1.f}) {
            k.box({s * 2.12f, 0, .0f}, {.18f, 3.9f, .8f}, old, .02f);
            k.box({0, s * 1.87f, .0f}, {4.4f, .18f, .8f}, old, .02f);
        }
        oil_transformer(group("Oil transformer", trafo, at(c + Z * .15f) * Mat4::rotation_z(0) * Mat4::scale(1.12f)), green, zinc, glaze, black);

        // Overhead leads return to post insulators above the gable doorway.
        CurveSet lead;
        lead.name = "Generator leads";
        lead.type = CurveSet::CurveType::RoundBSpline;
        lead.material = black;
        lead.part = trafo;
        auto w = group("Wall bushings", trafo);
        for (int i = 0; i < 3; i++) {
            float y = c.y - .5f + .55f * i;
            bushing(w, {east + .02f, y, 4.3f}, X, .42f, .05f, glaze, zinc);
            Vec3 a{east + .6f, y, 4.3f}, b = c + Vec3{(i - 1) * .62f * 1.12f + (i - 1) * .16f, .16f, .15f + 2.97f * 1.12f};
            Path p;
            for (int j = 0; j <= 9; j++) {
                float t = j / 9.f;
                p.push_back(lerp(a, b, t) - Z * (.22f * std::sin(kPi * t)));
            }
            lead.add_strand(p, std::vector<float>(p.size(), .011f));
        }
        asset.curves.push_back(std::move(lead));

        // Chain link is two crossed families of spiral wire between pipe posts.
        auto f = group("Fence posts", fence);
        CurveSet mesh;
        mesh.name = "Chain link";
        mesh.material = zinc;
        mesh.part = fence;
        float x0 = c.x - 2.75f, x1 = c.x + 2.9f, y0 = c.y - 2.7f, y1 = c.y + 2.6f;
        Path ring{{x0, y0, 0}, {x1, y0, 0}, {x1, y1, 0}, {x0, y1, 0}, {x0, y0, 0}};
        constexpr float h = 2.05f, cell = .085f;
        for (int e = 0; e < 4; e++) {
            Vec3 a = ring[e], b = ring[e + 1], u = normalize(b - a);
            float l = length(b - a);
            for (int i = 0; i < 3; i++) {
                Vec3 p = lerp(a, b, i / 3.f);
                f.rod(p - Z * .6f, p + Z * (h + .06f), i ? .024f : .036f, zinc, 12);
                f.lathe({{0, 0}, {.04f, 0}, {.03f, .035f}, {0, .05f}}, zinc, 12, p + Z * (h + .05f));
                f.lathe({{.14f, -.3f}, {.13f, .05f}, {0, .07f}}, old, 14, p);
            }
            for (float z : {.09f, h}) f.rod(a + Z * z, b + Z * z, .019f, zinc, 8);
            for (float d = -h; d < l; d += cell)
                for (float s : {-1.f, 1.f}) {
                    float t0 = std::max(d, 0.f), t1 = std::min(d + h, l);
                    if (t1 - t0 < .03f) continue;
                    float z0 = s > 0 ? t0 - d : h - (t0 - d), z1 = s > 0 ? t1 - d : h - (t1 - d);
                    mesh.add_strand({a + u * t0 + Z * (z0 + .04f), a + u * t1 + Z * (z1 + .04f)}, {.0019f, .0019f});
                }
        }
        asset.curves.push_back(std::move(mesh));
        f.box({x1 + .035f, c.y, 1.35f}, {.012f, .5f, .36f}, yellow, 0);
        f.in(facing({x1 + .042f, c.y, 1.35f}, X)).text("HV", .2f, black);
        f.box({c.x, y1 + .035f, 1.35f}, {.5f, .012f, .36f}, yellow, 0);
        f.in(facing({c.x, y1 + .042f, 1.35f}, Y)).text("HV", .2f, black);
    }

    void ground() {
        apron(gravel, {9.7f, 4.9f}, {6.25f, 4.1f}, 1.2f, mat_id(B::GravelRoad), .06f, 0, .17f, .35f);
        apron(gravel, {east + 4.4f, -2.2f}, {4, 4.2f}, 1.2f, mat_id(B::GravelRoad), .052f, 1, .17f, .4f);
        apron(gravel, {-4.4f, 5.6f}, {2.6f, 3.2f}, 1.2f, mat_id(B::GravelRoad), .045f, 2, .16f, .35f);
        apron(gravel, {19.2f, 5.4f}, {5.2f, 1.9f}, .5f, mat_id(B::GravelRoad), .04f, 3, .17f, .35f);
        CutoutVolume v;
        v.center = {-4.5f, 3, 0};
        v.half_extents = {29.5f, 20, 3};
        v.blend_width = 6;
        asset.cutouts.push_back(v);
        v.kind = CutoutVolume::Kind::ChannelTrough;
        v.target_z = bed;
        v.surface_material = mat_id(B::GravelRoad);
        for (auto& t : trenches) {
            v.center = {t.c.x, t.c.y, bed};
            v.axis_x = radial(t.turn);
            v.axis_y = radial(t.turn + kHalfPi);
            v.half_extents = {t.half.x, t.half.y, 2};
            v.blend_width = t.blend;
            asset.cutouts.push_back(v);
        }

        auto& m = stock.emplace_back();
        m.name = "Penstock spur";
        m.default_material = turf;
        m.default_part = hill;
        constexpr float cell = .24f, x0 = -34, y0 = -17;
        constexpr int nx = 124, ny = 132;
        for (int j = 0; j <= ny; j++)
            for (int i = 0; i <= nx; i++) {
                float x = x0 + cell * i, y = y0 + cell * j, h = height(x, y);
                m.positions.push_back({x, y, h - .14f * smoothstep(.3f, .02f, h)});
                m.uvs.push_back({x, y});
                SurfaceAttrs a;
                a.color_jitter = gradient_noise({x * 1.1f, y * 1.1f, 6});
                m.attrs.push_back(a);
            }
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) {
                uint32_t a = j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
                Vec3 p = m.positions[a];
                if (std::max({m.positions[a].z, m.positions[b].z, m.positions[c].z, m.positions[d].z}) < -.12f) continue;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
                // The maintained bench and steep cuts expose stony subsoil.
                float grit = gradient_noise({p.x * .7f, p.y * .7f, 5}) + .5f * gradient_noise({p.x * 3, p.y * 3, 8});
                float bench = smoothstep(2.6f, 1.2f, std::abs(p.y - pipe_y - .3f)) * float(p.x > head_x - 3 && p.x < -6);
                float steep = length(Vec2{m.positions[b].z - p.z, m.positions[d].z - p.z}) / cell;
                MaterialId mat = bench + .7f * grit > .55f ? mat_id(B::GravelRoad) : steep + .8f * grit > 1.45f ? soil : m.default_material;
                m.face_materials.insert(m.face_materials.end(), 2, mat);
            }
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);

        std::array<InstanceGroup, 5> g;
        for (int i = 0; i < 5; i++) {
            Prototype p;
            p.name = "Quarried armour stone";
            RockOptions o;
            o.subdivisions = 3;
            o.fracture_planes = 14;
            o.part = rock;
            o.material = mat_id(i > 2 ? B::SierraGraniteMossy : B::SierraGranite);
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("armour", i), {1, .8f, .68f}, o));
            g[i].prototype_index = asset.add_prototype(std::move(p));
        }
        auto place = [&](Rng& r, Vec3 p, float s, float tone) {
            float yaw = r.uniform() * kTwoPi, tip = r.range(-.5f, .5f);
            InstanceState st;
            st.tint_scale = Vec3(tone * r.range(.7f, 1.1f));
            if (p.z < level + .15f) st.moisture = .7f;
            g[r.range_int(0, 4)].add(at(p) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tip) * Mat4::scale(s), st);
        };
        int kept = 0;
        for (int i = 0; i < 5200 && kept < 640; i++) {
            Rng r(seed.child("riprap", i));
            float x = r.range(-6, 19), y = r.range(half + 5.4f, 25), z = bank(x, y);
            float s = .15f + .42f * std::pow(r.uniform(), 1.7f);
            bool wing = y < half + 7.6f && std::abs(x - race_x) < race_w + .5f + (y - half - 5.3f) * 1.05f;
            if (wing || z < level - .45f || z > -.03f || !r.chance(y < 17 ? 1.f : .55f)) continue;
            place(r, {x, y, z + .16f * s}, s, 1);
            kept++;
        }
        for (int i = 0; i < 230; i++) {
            Rng r(seed.child("hillside", i));
            float x = r.range(-32, -6), y = r.range(-14, 10.5f), h = height(x, y);
            float s = .14f + .62f * std::pow(r.uniform(), 3.f);
            if (h < .4f || std::abs(y - pipe_y - .3f) < 2.9f) continue;
            place(r, {x, y, h - .12f * s}, s, .85f);
        }
        for (auto& i : g) asset.instances.push_back(std::move(i));

        strew(gravel, plants, {-34, -17}, {25, 26}, 50000, 80000, [&](float x, float y) {
            float h = height(x, y), e = std::min({std::max(std::abs(x - 9.7f) - 6.25f, std::abs(y - 4.9f) - 4.1f),
                                                std::max(std::abs(x - east - 4.4f) - 4, std::abs(y + 2.2f) - 4.2f),
                                                std::max(std::abs(x + 4.4f) - 2.6f, std::abs(y - 5.6f) - 3.2f),
                                                std::max(std::abs(x - 19.2f) - 5.2f, std::abs(y - 5.4f) - 1.9f)});
            if (std::max(std::abs(x - mid) - len * .5f, std::abs(y) - half) < .2f) return Vec3{};
            if (std::max(std::abs(x - east - 4.4f) - 2.2f, std::abs(y + 1.4f) - 1.95f) < .06f) return Vec3{};
            if (y > half - .2f && bank(x, y) < -.3f) return Vec3{};
            if (y > half && y < half + 5.5f && std::abs(x - race_x) < race_w + .45f) return Vec3{};
            if (std::abs(x - bend_x) < 1.7f && std::abs(y - pipe_y) < 1.7f) return Vec3{};
            bool bench = h > .1f && std::abs(y - pipe_y - .3f) < 2.3f;
            bool tank = std::abs(x - head_x + 1.9f) < 2.15f && std::abs(y - pipe_y) < 2.2f;
            if (tank) return Vec3{};
            float clump = .52f + 1.2f * gradient_noise({x * .45f, y * .45f, 2});
            float fade = smoothstep(26, 20.5f, y) * smoothstep(-17, -11.5f, y) * smoothstep(25, 19.f, x) * smoothstep(-34, -27, x);
            if (bench) return Vec3{.6f, .06f, h};
            return Vec3{e < 0 ? .8f : .07f, fade * saturate(clump) * (e < -.5f ? .02f : .5f), std::max(h, 0.f) + (e < -.7f ? .04f : 0) + (y > half + 5.5f ? bank(x, y) : 0)};
        }, 1.25f);
    }

    InstanceGroup rivets{};

    void build() {
        asset.asset_name = "small_hydro_penstock_powerhouse";
        asset.category = "structure.energy";
        start_bolts(wall, zinc);
        Prototype p;
        p.name = "Domed rivet";
        Kit head{p.meshes.emplace_back(), pipe};
        head.lathe({{1, -.2f}, {.97f, .12f}, {.78f, .44f}, {.42f, .66f}, {0, .72f}}, steel, 10);
        rivets.prototype_index = asset.add_prototype(std::move(p));
        hall();
        covering();
        penstock();
        header_tank();
        tailrace();
        switchyard();
        ground();
        asset.instances.push_back(std::move(rivets));
        auto& t = asset.terrain_hint;
        t.patch_radius = 38;
        t.slope_deg = .9f;
        t.relief_amplitude = .4f;
        t.ground_material = t.accent_material = mat_id(B::MossLichen);
        t.accent_radius = 14;
        t.grass_density = .9f * (1 - .95f * env.burn_severity);
        t.preferred_target_z = 3;
        t.preferred_camera_dist = 30;
        close(520000);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    Powerhouse h{{out, seed, env, params}};
    h.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("small_hydro_penstock_powerhouse", "structure.energy",
                    "Run-of-river powerhouse with inclined riveted penstock, header tank, tailrace and step-up transformer", generate)
