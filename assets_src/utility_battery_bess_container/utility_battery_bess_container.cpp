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

struct Storage : Site {
    int units = int(std::lround(clampf(params.get_float("containers", 2), 1, 4)));
    float len = clampf(params.get_float("container_length", 12), 6, 15), deep = 2.44f, tall = 2.86f;
    float pitch = 5.3f, pad_z = .16f;
    float cx = -3.1f; // Enclosures leave the +x end of the pad to the power skid
    float px = len * .5f + 4.6f, py = units * pitch * .5f + .55f;
    float skid_x = cx + len * .5f + 3.7f;

    PartId pad = asset.register_part("Reinforced equipment pad", "energy.foundation");
    PartId shell = asset.register_part("Battery enclosure cabinets", "energy.battery_enclosure");
    PartId doors = asset.register_part("Battery bay doors", "energy.battery_door");
    PartId hvac = asset.register_part("Thermal management chillers", "energy.hvac");
    PartId vents = asset.register_part("Explosion relief panels", "energy.vent");
    PartId power = asset.register_part("Inverter and switchgear skid", "energy.inverter");
    PartId trafo = asset.register_part("Medium-voltage transformer", "energy.transformer");
    PartId guard = asset.register_part("Crash bollards", "infrastructure.barrier");
    PartId cable = asset.register_part("Cable trench and conduit", "energy.cable");
    PartId labels = asset.register_part("Safety markings", "infrastructure.sign");
    PartId light = asset.register_part("Yard light and camera mast", "infrastructure.lighting");
    PartId gravel = asset.register_part("Drained yard aggregate", "ground.gravel");
    PartId plants = asset.register_part("Yard margin weeds", "vegetation.grass");

    MaterialId white = finish("polyester_white", {.6f, .605f, .59f}, .57f, .4f);
    MaterialId trim = finish("trim_grey", {.27f, .282f, .286f}, .29f, .46f);
    MaterialId base = finish("skid_charcoal", {.045f, .048f, .052f}, .07f, .55f);
    MaterialId fin = finish("condenser_fin", {.075f, .08f, .084f}, .1f, .5f, .45f);
    MaterialId black = finish("fan_black", {.017f, .017f, .018f}, .027f, .55f);
    MaterialId zinc = finish("mill_galvanized", {.35f, .37f, .38f}, .26f, .43f, .85f);
    MaterialId green = finish("munsell_grey_green", {.115f, .15f, .125f}, .2f, .44f);
    MaterialId yellow = finish("bollard_yellow", {.69f, .38f, .02f}, .58f, .46f);
    MaterialId red = finish("signal_red", {.46f, .028f, .02f}, .46f, .42f);
    MaterialId amber = finish("strobe_amber", {.6f, .2f, .012f}, .5f, .12f);
    MaterialId glaze = finish("bushing_glaze", {.17f, .062f, .032f}, .2f, .16f);
    MaterialId rubber = finish("gasket", {.02f, .02f, .02f}, .03f, .75f);
    MaterialId concrete = slab("broomed_concrete", {.29f, .278f, .25f}, .31f);
    MaterialId kerf = finish("joint_sealant", {.055f, .053f, .049f}, .07f, .85f);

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
    // Sheet panel dense enough to carry rain marks and settled dust.
    void sheet(const Kit& k, Vec3 c, Vec3 half, MaterialId mat, uint64_t key, float dirt) {
        Mesh m = geom_ops::make_box(half, mat, k.part, 18);
        Rng r(seed.child("sheet", key));
        Vec3 shift = r.unit_sphere() * 51;
        for (size_t i = 0; i < m.positions.size(); i++) {
            Vec3 p = m.positions[i];
            float pool = fbm(shift + p * Vec3{.55f, .9f, .4f}, 3), run = gradient_noise(shift + p * Vec3{4.4f, 4.4f, .3f});
            m.attrs[i].color_jitter = .3f * pool - .22f * dirt * wear;
            m.attrs[i].wear = saturate(dirt * wear * (.45f + 1.3f * pool));
            m.attrs[i].drip_factor = saturate(dirt * wear * (.25f + run));
        }
        k.add(m, at(c));
    }

    void louvers(const Kit& k, float w, float lo, float hi, float step, MaterialId mat) {
        for (float z = lo + step * .5f; z < hi; z += step)
            k.in(at({0, 0, z}) * Mat4::rotation_x(-.62f)).box({}, {w, step * 1.15f, .0025f}, mat, 0);
        for (float s : {-1.f, 1.f}) k.box({s * w * .5f, 0, (lo + hi) * .5f}, {.02f, step, hi - lo}, mat, 0);
    }

    // Local front faces +y. Recesses are real voids with coils at the back.
    void side(const Kit& k, float bay, int kind, Seed key, bool front) {
        Rng r(key);
        float lo = .3f, hi = tall - .16f, h = hi - lo, mid = (lo + hi) * .5f;
        if (kind == 0) {
            auto d = k.as(doors);
            for (float s : {-1.f, 1.f}) {
                float w = bay * .5f - .022f, x = s * bay * .25f, ajar = r.normal(0, .0012f);
                d.box({x, .018f + ajar, mid}, {w, .04f, h - .03f}, white, .008f, r.range(-.12f, .12f));
                // Pressed stiffening panel and lower pressure vent.
                d.box({x, .04f + ajar, mid + .32f}, {w - .16f, .008f, h * .56f}, white, .0035f, -.05f);
                for (int i = 0; i < 6; i++) d.box({x, .043f + ajar, lo + .26f + .05f * i}, {w * .56f, .012f, .018f}, trim, .002f);
                for (float z : {.12f, .5f, .88f}) d.lathe({{0, 0}, {.013f, 0}, {.013f, .11f}, {0, .11f}}, zinc, 10, {s * (bay * .5f - .02f), .045f, lo + h * z});
            }
            d.box({0, .02f, mid}, {.012f, .035f, h}, rubber, 0);
            d.box({.075f, .052f, mid + .02f}, {.036f, .022f, .27f}, black, .005f);
            d.rod({.075f, .07f, mid - .08f}, {.075f, .07f, mid + .1f}, .009f, zinc, 8);
            auto l = k.as(labels);
            l.box({-bay * .25f, .046f, hi - .23f}, {.15f, .004f, .13f}, yellow, 0);
            l.in(facing({-bay * .25f, .0485f, hi - .23f}, Y)).text("DC", .07f, black);
        } else {
            auto c = k.as(hvac);
            c.box({0, -.34f, mid}, {bay - .1f, .05f, h - .1f}, fin, 0);
            for (float s : {-1.f, 1.f}) c.box({s * (bay * .5f - .035f), -.14f, mid}, {.07f, .34f, h}, white, .003f);
            for (float z : {lo + .04f, hi - .04f, lo + h * .47f}) c.box({0, -.14f, z}, {bay, .34f, .08f}, white, .003f);
            for (int i = 0; i < 4; i++) c.rod({-bay * .45f, -.29f, lo + .3f + .5f * i}, {bay * .45f, -.29f, lo + .3f + .5f * i}, .014f, zinc, 8);
            auto grille = c.in(at({0, -.045f, 0}));
            louvers(grille, bay - .17f, lo + .1f, lo + h * .47f - .05f, .066f, trim);
            louvers(grille, bay - .17f, lo + h * .47f + .05f, hi - .1f, .066f, trim);
            for (float x : {-bay * .22f, bay * .22f}) c.box({x, -.03f, mid}, {.018f, .025f, h - .1f}, trim, 0);
            if (front) c.box({0, .01f, lo + h * .47f}, {.4f, .006f, .05f}, black, 0);
        }
    }

    void enclosure(int index) {
        float y = (index - (units - 1) * .5f) * -pitch;
        Seed key = seed.child("unit", index);
        auto k = group("Battery enclosure", shell, at({cx, y, pad_z}));
        int bays = std::max(4, int(std::lround(len / 1.5f)));
        float bay = (len - .24f) / bays, w = deep * .5f;
        for (float s : {-1.f, 1.f}) k.box({0, s * (w - .13f), .13f}, {len, .2f, .22f}, base, .006f);
        for (int i = 0; i <= 5; i++) k.box({(i / 5.f - .5f) * (len - .25f), 0, .11f}, {.18f, deep - .3f, .18f}, base, 0);
        k.box({0, 0, .26f}, {len, deep, .08f}, white, .008f);
        for (float sx : {-1.f, 1.f})
            for (float sy : {-1.f, 1.f}) {
                k.box({sx * (len * .5f - .06f), sy * (w - .06f), tall * .5f + .1f}, {.12f, .12f, tall - .2f}, white, .012f);
                for (float z : {.29f, tall - .03f}) k.box({sx * (len * .5f - .085f), sy * (w - .08f), z}, {.178f, .17f, .118f}, white, .012f);
            }
        std::vector<int> kind(bays, 0);
        for (int i : {bays / 4, bays - 1 - bays / 4}) kind[i] = 1;
        for (int i = 0; i < bays; i++) {
            float x = (i + .5f - bays * .5f) * bay, inset = kind[i] ? .37f : .012f;
            k.box({x, 0, tall * .5f + .08f}, {bay, deep - 2 * inset, tall - .4f}, kind[i] ? black : white, 0);
            for (float s : {-1.f, 1.f}) {
                Mat4 face = at({x, s * w, 0}) * Mat4::rotation_z(s > 0 ? 0 : kPi);
                side(k.in(face), bay - .035f, kind[i], key.child("bay", 2 * i + (s > 0)), s > 0);
                k.in(face).box({-bay * .5f, .012f, tall * .5f + .08f}, {.035f, .03f, tall - .42f}, white, .004f);
            }
        }
        for (float s : {-1.f, 1.f}) k.box({0, s * (w - .02f), tall - .07f}, {len, .075f, .14f}, white, .008f);

        // Roof carries welded side flashing and slightly raised hatch curbs.
        sheet(k, {0, 0, tall - .035f}, {len * .5f - .015f, w - .015f, .03f}, white, index, 1);
        for (int i = 1; i < bays; i++) k.box({(i - bays * .5f) * bay, 0, tall + .006f}, {.045f, deep - .14f, .028f}, white, .005f, -.12f);
        for (int i = 0; i < bays; i++) {
            float x = (i + .5f - bays * .5f) * bay;
            if (kind[i]) {
                auto f = k.as(hvac);
                f.box({x, 0, tall + .06f}, {bay - .16f, deep - .26f, .13f}, trim, .012f);
                for (float s : {-1.f, 1.f}) fan(f.in(at({x, s * .52f, tall + .125f})), .455f, key.child("fan", 2 * i + (s > 0)));
            } else {
                auto v = k.as(vents);
                for (float s : {-1.f, 1.f}) relief(v.in(at({x, s * .54f, tall + .005f}) * Mat4::rotation_z(s > 0 ? 0 : kPi)), bay - .42f, .82f);
            }
        }
        // End walls: numbering, disconnect, stop button and strobe.
        for (float s : {-1.f, 1.f}) {
            auto e = k.in(at({s * len * .5f, 0, 0}) * Mat4::rotation_z(s > 0 ? -kHalfPi : kHalfPi));
            sheet(e, {0, -.05f, tall * .5f + .08f}, {w - .11f, .025f, tall * .5f - .21f}, white, 20 + 2 * index + (s > 0), .55f);
            for (int i = 0; i < 9; i++) e.box({-w + .32f + i * (deep - .64f) / 8, -.018f, tall * .5f + .08f}, {.07f, .025f, tall - .56f}, white, .009f);
            auto l = e.as(labels);
            l.box({0, .004f, 2.05f}, {1.12f, .008f, .42f}, white, 0);
            l.in(facing({0, .0085f, 2.05f}, Y)).text("BESS 0" + std::string(1, char('1' + index)), .21f, black);
            l.in(facing({-.62f, .006f, 1.38f}, Y) * Mat4::rotation_z(kPi / 4)).box({}, {.27f, .27f, .006f}, red, 0);
            l.box({.62f, .006f, 1.38f}, {.28f, .008f, .2f}, yellow, 0);
            l.in(facing({.62f, .0105f, 1.38f}, Y)).text("HV", .12f, black);
            if (s > 0) {
                e.as(power).box({-.05f, .09f, 1.1f}, {.42f, .2f, .6f}, trim, .012f);
                e.as(power).lathe({{0, 0}, {.035f, 0}, {.035f, .03f}, {.045f, .035f}, {.045f, .06f}, {0, .065f}}, red, 18, {-.05f, .19f, 1.22f}, Y);
            }
            l.lathe({{.055f, 0}, {.055f, .03f}, {.045f, .04f}, {.045f, .12f}, {.02f, .145f}, {0, .15f}}, amber, 18, {s * .8f, .06f, tall - .28f});
            l.box({s * .8f, .035f, tall - .3f}, {.13f, .12f, .03f}, trim, .004f);
        }
        for (float s : {-1.f, 1.f})
            for (float x : {-.46f, 0.f, .46f}) {
                k.box({x * len, s * (w + .05f), .035f}, {.24f, .16f, .02f}, zinc, .002f);
                bolt(k, {x * len, s * (w + .08f), .045f}, Z, .018f);
            }
    }

    void fan(const Kit& k, float r, Seed key) {
        Rng rng(key);
        k.lathe({{r + .025f, -.02f}, {r + .025f, .1f}, {r + .01f, .115f}, {r - .01f, .1f}, {r - .035f, -.01f}}, black, 48);
        k.lathe({{r - .03f, -.015f}, {0, -.012f}}, mat_id(B::DarkInterior), 32);
        k.lathe({{.115f, .0f}, {.115f, .055f}, {.09f, .07f}, {0, .072f}}, black, 24);
        float phase = rng.uniform() * kTwoPi;
        for (int b = 0; b < 7; b++) {
            Mesh m;
            m.default_material = trim;
            m.default_part = k.part;
            m.double_sided = true;
            for (int i = 0; i <= 5; i++) {
                float t = i / 5.f, q = lerpf(.1f, r - .045f, t), sweep = phase + kTwoPi * b / 7 + .32f * t;
                m.positions.push_back(radial(sweep - .19f, q, .012f));
                m.positions.push_back(radial(sweep + .26f, q, .058f));
                uint32_t v = 2 * i;
                if (i) m.indices.insert(m.indices.end(), {v - 2, v, v + 1, v - 2, v + 1, v - 1});
            }
            k.add(m);
        }
        for (int i = 1; i <= 7; i++) {
            Path ring;
            for (int j = 0; j <= 40; j++) ring.push_back(radial(kTwoPi * j / 40, r * i / 7.2f, .115f));
            k.pipe(ring, .0032f, zinc, 0, 5);
        }
        for (int i = 0; i < 4; i++) k.rod(radial(kPi * i / 4, r + .01f, .11f), radial(kPi * i / 4 + kPi, r + .01f, .11f), .0045f, zinc, 6);
    }

    // Hinged deflagration vent, scored along its burst lines.
    void relief(const Kit& k, float w, float d) {
        k.box({0, 0, .03f}, {w + .1f, d + .1f, .06f}, trim, .008f);
        k.box({0, 0, .068f}, {w, d, .018f}, white, .006f, .1f);
        for (float s : {-1.f, 1.f}) k.bar({s * w * .47f, -d * .46f, .078f}, {0, 0, .083f}, .014f, .005f, trim);
        for (float s : {-1.f, 1.f}) k.bar({s * w * .47f, d * .46f, .078f}, {0, 0, .083f}, .014f, .005f, trim);
        for (float s : {-1.f, 1.f}) k.lathe({{0, -.08f}, {.018f, -.08f}, {.018f, .08f}, {0, .08f}}, zinc, 10, {s * w * .3f, -d * .5f - .02f, .075f}, X);
        k.as(labels).box({0, d * .33f, .08f}, {.3f, .1f, .003f}, red, 0);
        for (int i = 0; i < 4; i++)
            for (float s : {-1.f, 1.f}) bolt(k, {(i / 3.f - .5f) * w, s * (d * .5f + .025f), .061f}, Z, .009f);
    }

    void power_skid() {
        auto k = group("Power conversion skid", power, at({skid_x, 0, pad_z}));
        // The skid runs across the pad, parallel to the enclosure end walls.
        for (float s : {-1.f, 1.f}) k.girder({s * 1.08f, -3.35f, .1f}, {s * 1.08f, 3.35f, .1f}, .2f, .13f, base);
        for (int i = 0; i <= 6; i++) k.girder({-1.08f, -3.3f + 1.1f * i, .1f}, {1.08f, -3.3f + 1.1f * i, .1f}, .16f, .09f, base);
        for (float y : {-3.3f, 3.3f})
            for (float x : {-.8f, .8f}) k.lathe({{.05f, -.07f}, {.05f, .07f}}, zinc, 14, {x, y, .1f}, Y);
        k.box({0, 0, .205f}, {2.24f, 6.7f, .012f}, trim, 0);
        auto inverter = k.in(at({0, 1.75f, .21f}));
        inverter.box({0, 0, 1.08f}, {1.5f, 2.6f, 2.16f}, white, .02f);
        sheet(inverter, {0, 0, 2.2f}, {.82f, 1.38f, .03f}, white, 60, 1);
        for (float s : {-1.f, 1.f}) {
            auto f = inverter.in(at({s * .755f, 0, 0}) * Mat4::rotation_z(s > 0 ? -kHalfPi : kHalfPi));
            for (int i = 0; i < 3; i++) {
                float x = (i - 1) * .86f;
                f.box({x, .014f, 1.06f}, {.82f, .03f, 2.02f}, white, .007f, .05f * (i - 1));
                louvers(f.in(at({x, .034f, 0})), .6f, .22f, .62f, .045f, trim);
                f.box({x, .031f, 1.76f}, {.6f, .004f, .34f}, black, 0);
                louvers(f.in(at({x, .034f, 0})), .6f, 1.58f, 1.94f, .045f, trim);
                f.box({x + .33f, .045f, 1.13f}, {.03f, .025f, .22f}, black, .004f);
            }
            f.as(labels).box({0, .031f, 1.34f}, {.2f, .004f, .16f}, yellow, 0);
            f.as(labels).in(facing({0, .0335f, 1.34f}, Y)).text("HV", .1f, black);
        }
        for (float y : {-.78f, 0.f, .78f}) {
            auto f = inverter.in(at({0, y, 2.235f}));
            f.box({0, 0, .06f}, {.74f, .74f, .12f}, trim, .01f);
            fan(f.in(at({0, 0, .12f})), .3f, seed.child("inverter fan", int(y * 100) + 200));
        }
        // LV busway joins the inverter to the transformer throat.
        k.box({0, .16f, 1.55f}, {.62f, .72f, .34f}, trim, .012f);
        oil_transformer(k.as(trafo).in(at({0, -1.55f, .21f}) * Mat4::rotation_z(kHalfPi) * Mat4::scale(.92f)), green, zinc, glaze, base);
        k.box({0, -3.02f, 1.05f}, {1.5f, .55f, 1.65f}, green, .015f);
    }

    void ground() {
        auto k = group("Concrete pad", pad);
        float w = .02f;
        Profile outline{{-px, -py}, {px, -py}, {px, py}, {-px, py}};
        k.prism(outline, -.55f, pad_z - .004f, concrete, w);
        // The broom finish picks up tyre dust and rain shadows between bays.
        sheet(k, {0, 0, pad_z - .02f}, {px - .03f, py - .03f, .02f}, concrete, 90, .8f);
        int nx = std::max(1, int(std::lround(2 * px / 3.4f))), ny = std::max(1, int(std::lround(2 * py / 3.4f)));
        for (int i = 1; i < nx; i++) k.box({(2.f * i / nx - 1) * px, 0, pad_z}, {.009f, 2 * py - .05f, .002f}, kerf, 0);
        for (int i = 1; i < ny; i++) k.box({0, (2.f * i / ny - 1) * py, pad_z}, {2 * px - .05f, .009f, .002f}, kerf, 0);
        // Chequer-plate covers over the DC cable trench.
        auto c = k.as(cable);
        float x = cx + len * .5f + 1.1f;
        for (int i = 0; i < int(2 * py / .82f) - 1; i++)
            c.box({x, -py + .8f + .82f * i, pad_z + .008f}, {.68f, .808f, .014f}, zinc, .003f, .1f * ((i * 7) % 3 - 1));
        c.box({(x + skid_x - 1.1f) * .5f + .15f, 0, pad_z + .008f}, {skid_x - 1.1f - x - .3f, .68f, .014f}, zinc, .003f);
        for (int u = 0; u < units; u++) {
            float y = (u - (units - 1) * .5f) * -pitch;
            c.box({x - .55f, y - .4f, pad_z + .008f}, {.42f, .6f, .014f}, zinc, .003f);
            for (int i = 0; i < 3; i++)
                c.pipe({{cx + len * .5f - .1f, y - .6f + .2f * i, pad_z + .2f}, {x - .52f, y - .6f + .2f * i, pad_z + .2f}, {x - .52f, y - .6f + .2f * i, pad_z - .02f}}, .045f, zinc, .16f, 14);
        }

        auto b = group("Bollards", guard);
        auto post = [&](float x, float y, uint64_t key) {
            Rng r(seed.child("bollard", key));
            float tx = r.normal(0, .009f), ty = r.normal(0, .009f);
            auto p = b.in(at({x, y, 0}) * Mat4::rotation_x(tx) * Mat4::rotation_y(ty));
            p.lathe({{0, -.8f}, {.084f, -.8f}, {.084f, 1.08f}, {.075f, 1.13f}, {.045f, 1.165f}, {0, 1.175f}}, yellow, 24);
            for (float z : {.72f, .92f}) p.lathe({{.0852f, z}, {.0852f, z + .075f}}, black, 24);
            p.lathe({{.2f, -.3f}, {.2f, .055f}, {.16f, .085f}, {0, .085f}}, concrete, 20);
        };
        int n = int(2 * px / 2.35f);
        for (int i = 0; i <= n; i++) {
            float x = (2.f * i / n - 1) * (px - .2f);
            post(x, py + .75f, i);
            if (i % 2 == 0) post(x, -py - .75f, 40 + i);
        }
        for (float y : {-py * .6f, 0.f, py * .6f}) post(px + .75f, y, 80 + int(y * 10));

        // Mast at the back corner with luminaire, camera and lightning rod.
        auto l = group("Light mast", light, at({-px - .9f, -py - .4f, 0}));
        l.lathe({{.26f, -.7f}, {.26f, .3f}, {.23f, .34f}, {0, .34f}}, concrete, 28);
        l.lathe({{.15f, .34f}, {.15f, .36f}, {.075f, .37f}, {.075f, .8f}, {.045f, 5.2f}, {0, 5.22f}}, zinc, 24);
        bolt_circle(l, Z * .36f, Z, .115f, 6, .017f);
        l.pipe({{0, 0, 5.0f}, {.5f, .5f, 5.25f}, {.95f, .95f, 5.25f}}, .024f, zinc, .3f, 10);
        l.in(at({1.1f, 1.1f, 5.23f}) * Mat4::rotation_z(kPi / 4)).box({}, {.58f, .27f, .07f}, trim, .02f);
        l.box({0, .16f, 4.3f}, {.1f, .22f, .1f}, white, .02f);
        l.rod({0, 0, 5.2f}, {0, 0, 5.7f}, .007f, zinc, 8);
        l.box({.0f, .12f, 1.4f}, {.24f, .16f, .38f}, trim, .01f);

        apron(gravel, {0, 0}, {px + 3.6f, py + 3.8f}, 1.4f, mat_id(B::GravelRoad), .035f, 0, .17f, .55f);
        CutoutVolume v;
        v.half_extents = {px + 5, py + 5.2f, 2};
        v.blend_width = 6;
        asset.cutouts.push_back(v);
        strew(gravel, plants, {-px - 6, -py - 6}, {px + 6, py + 6}, 24000, 7000, [&](float x, float y) {
            float d = std::max(std::abs(x) - px, std::abs(y) - py);
            if (d < .04f) return Vec3{};
            float e = d - 3.7f, clump = .45f + 1.2f * gradient_noise({x * .6f, y * .6f, 9});
            return Vec3{e < 0 ? .85f : .22f, saturate(clump) * (.55f * smoothstep(-.7f, .6f, e) * smoothstep(3, .6f, e) + .018f + .1f * (d < .16f)), e < -.6f ? .034f : .004f};
        });
    }

    void build() {
        asset.asset_name = "utility_battery_bess_container";
        asset.category = "structure.energy";
        start_bolts(shell, zinc);
        for (int i = 0; i < units; i++) enclosure(i);
        power_skid();
        ground();
        auto& t = asset.terrain_hint;
        t.patch_radius = 28;
        t.slope_deg = .8f;
        t.relief_amplitude = .22f;
        t.ground_material = t.accent_material = mat_id(B::SierraSoil);
        t.accent_radius = 10;
        t.grass_density = 1.2f * (1 - .95f * env.burn_severity);
        t.preferred_target_z = 1.5f;
        t.preferred_camera_dist = 20;
        close(units * 38000 + 18500 + px * py * 4 * .7 * 2400);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    Storage s{{out, seed, env, params}};
    s.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("utility_battery_bess_container", "structure.energy",
                    "Grid battery pad with liquid-cooled enclosures, relief vents, inverter skid and transformer", generate)
