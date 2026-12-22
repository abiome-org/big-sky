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
    // Mottling comes from vertex attributes on shells smooth enough to need none.
    MaterialId smooth(const char* name, Vec3 rgb, float nir, float rough) {
        auto m = asset.custom_materials.get(finish(name, rgb, nir, rough));
        m.micro_detail = MicroDetailType::None;
        return asset.custom_materials.set_material(m);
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

struct Tracker : Site {
    int modules = 2 * int(std::lround(clampf(params.get_float("modules", 16), 4, 40) / 2));
    float tilt = deg_to_rad(clampf(params.get_float("tilt_deg", env.wind_damage > .6f ? 4 : 25), -55, 55));
    float axle = clampf(params.get_float("axis_height", 1.62f), 1.4f, 2.6f);
    static constexpr float wide = 1.092f, tall = 2.256f, gap = .02f, drive_gap = .3f, tube_r = .0655f, deep = .035f;
    float half = modules / 2 * (wide + gap) + drive_gap * .5f;
    float lift = tube_r + .062f; // Module underside above the tube axis

    PartId cells = asset.register_part("Monocrystalline cell strings", "solar.panel");
    PartId frames = asset.register_part("Anodized module frames", "solar.frame");
    PartId rack = asset.register_part("Torque tube and module rails", "solar.racking");
    PartId piles = asset.register_part("Driven H-pile foundations", "solar.foundation");
    PartId drive = asset.register_part("Slew drive and controller", "solar.drive");
    PartId wiring = asset.register_part("DC string wiring", "solar.wiring");
    PartId gravel = asset.register_part("Aggregate maintenance strip", "ground.gravel");
    PartId plants = asset.register_part("Arid bunchgrass", "vegetation.grass");

    MaterialId glazed(const char* name, Vec3 rgb, float nir, float rough) {
        auto m = asset.custom_materials.get(smooth(name, rgb, nir, rough));
        // Tempered cover glass forms the outer interface of every layer.
        m.coat_weight = .4f; // Antireflective texture subdues the bare-glass glint
        m.ior = 1.22f;
        m.coat_roughness = .045f + .05f * wear;
        m.weathering_tint = {.088f, .075f, .057f};
        m.thermal_emissivity = .86f;
        m.density_kg_m3 = 2480;
        return asset.custom_materials.set_material(m);
    }
    MaterialId cell = glazed("mono_perc_cell", {.0038f, .0066f, .0165f}, .03f, .24f);
    MaterialId sheet = glazed("laminate_margin", {.036f, .042f, .052f}, .075f, .5f);
    MaterialId silver = glazed("busbar_ribbon", {.062f, .066f, .072f}, .085f, .3f);
    MaterialId bus = glazed("interconnect_bar", {.21f, .22f, .23f}, .25f, .3f);
    MaterialId alu = finish("anodized_aluminum", {.5f, .51f, .515f}, .5f, .33f, .85f);
    MaterialId zinc = finish("batch_galvanized", {.37f, .39f, .4f}, .27f, .42f, .86f);
    MaterialId dull = finish("weathered_zinc", {.25f, .265f, .27f}, .21f, .58f, .7f);
    MaterialId gear = finish("gearbox_grey", {.17f, .178f, .182f}, .2f, .5f);
    MaterialId motor = finish("motor_black", {.026f, .027f, .029f}, .035f, .55f);
    MaterialId box = finish("polycarbonate_grey", {.46f, .465f, .45f}, .45f, .47f);
    MaterialId rubber = finish("pv_cable", {.012f, .012f, .012f}, .02f, .62f);
    MaterialId rear = finish("rear_laminate", {.04f, .046f, .06f}, .09f, .22f);
    MaterialId yellow = finish("warning_yellow", {.68f, .39f, .025f}, .56f, .5f);
    MaterialId ink = finish("legend_black", {.016f, .016f, .016f}, .03f, .6f);

    uint32_t module() {
        Prototype p;
        p.name = "144 half-cell bifacial module";
        auto& laminate = p.meshes.emplace_back();
        laminate.name = "Laminate";
        laminate.default_material = cell;
        laminate.default_part = cells;
        Kit l{laminate, cells};
        l.box({0, 0, deep - .0052f}, {wide - .016f, tall - .016f, .0055f}, sheet, 0);
        l.box({0, 0, deep - .0084f}, {wide - .018f, tall - .018f, .0006f}, rear, 0);

        // Pseudo-square wafers cut in half: only outer corners are clipped.
        Mesh m;
        m.default_material = cell;
        m.default_part = cells;
        constexpr float cw = .1725f, ch = .0885f, px = .1748f, py = .0907f, top = deep - .0021f;
        Rng r(seed.child("wafers"));
        auto quad = [&](float x0, float x1, float y0, float y1, float z, MaterialId mat, float tint) {
            uint32_t k = m.positions.size();
            for (Vec3 q : {Vec3{x0, y0, z}, Vec3{x1, y0, z}, Vec3{x1, y1, z}, Vec3{x0, y1, z}}) {
                m.positions.push_back(q);
                SurfaceAttrs a;
                a.color_jitter = tint;
                // Windborne dust dries in a crescent on the lower frame edge.
                float edge = std::exp((-tall * .5f - q.y) * 13);
                a.wear = wear * .9f * edge;
                a.drip_factor = wear * edge;
                m.attrs.push_back(a);
            }
            for (uint32_t j : {0, 1, 2, 0, 2, 3}) m.indices.push_back(k + j);
            m.face_materials.insert(m.face_materials.end(), 2, mat);
            m.face_parts.insert(m.face_parts.end(), 2, cells);
        };
        for (int j = 0; j < 24; j++)
            for (int i = 0; i < 6; i++) {
                float x = (i - 2.5f) * px, y = (j - 11.5f) * py + (j < 12 ? -.006f : .006f);
                float tint = r.range(-.55f, .55f), s = j % 2 ? 1 : -1, c = .0085f;
                quad(x - cw * .5f, x + cw * .5f, y - s * ch * .5f, y + s * (ch * .5f - c), top, cell, tint);
                quad(x - cw * .5f + c, x + cw * .5f - c, y + s * (ch * .5f - c), y + s * ch * .5f, top, cell, tint);
            }
        for (int i = 0; i < 6; i++)
            for (int b = 0; b < 10; b++) {
                float x = (i - 2.5f) * px + (b - 4.5f) * cw / 10;
                for (float s : {-1.f, 1.f}) quad(x - .0006f, x + .0006f, s > 0 ? .007f : -1.096f, s > 0 ? 1.096f : -.007f, top + .0002f, silver, 0);
            }
        for (float y : {-1.1015f, 0.f, 1.1015f}) quad(-.52f, .52f, y - .0022f, y + .0022f, top + .0002f, bus, 0);
        for (size_t i = 0; i < m.triangle_count(); i++) {
            auto* t = &m.indices[3 * i];
            Vec3 a = m.positions[t[0]], b = m.positions[t[1]], c = m.positions[t[2]];
            if (cross(b - a, c - a).z < 0) std::swap(t[1], t[2]);
        }
        l.add(m);

        // Hollow frame with a visible upper lip and an inward rear flange.
        auto& metal = p.meshes.emplace_back();
        metal.name = "Frame";
        Kit f{metal, frames};
        for (float s : {-1.f, 1.f}) {
            f.box({s * (wide * .5f - .001f), 0, deep * .5f}, {.002f, tall, deep}, alu, 0);
            f.box({s * (wide * .5f - .0055f), 0, deep - .0008f}, {.011f, tall, .0022f}, alu, .0007f);
            f.box({s * (wide * .5f - .015f), 0, .001f}, {.03f, tall, .002f}, alu, 0);
            f.box({0, s * (tall * .5f - .001f), deep * .5f}, {wide, .002f, deep}, alu, 0);
            f.box({0, s * (tall * .5f - .0055f), deep - .0006f}, {wide, .011f, .0024f}, alu, .0007f);
            f.box({0, s * (tall * .5f - .015f), .001f}, {wide, .03f, .002f}, alu, 0);
        }
        // Split junction boxes sit along the half-cell centreline.
        Kit w = f.as(wiring);
        for (float x : {-.36f, 0.f, .36f}) w.box({x, 0, deep - .018f}, {.075f, .055f, .018f}, rubber, .003f);
        w.box({.2f, .62f, deep - .009f}, {.09f, .06f, .0012f}, box, 0);
        return asset.add_prototype(std::move(p));
    }

    float station(int i) const {
        int pair = modules / 2;
        float s = i < pair ? -1.f : 1.f;
        int k = i < pair ? pair - 1 - i : i - pair;
        return s * (drive_gap * .5f + gap * .5f + (k + .5f) * (wide + gap));
    }

    void array() {
        InstanceGroup g;
        g.prototype_index = module();
        // Local y points up the slope; the glass faces +Y at positive tilt.
        Mat4 table = at(Z * axle) * Mat4::rotation_z(kPi) * Mat4::rotation_x(tilt);
        auto rails = group("Module rails", rack, table);
        for (int i = 0; i < modules; i++) {
            Rng r(seed.child("module", i));
            float x = station(i), twist = r.normal(0, .0022f), roll = r.normal(0, .0016f), dy = r.normal(0, .003f);
            float shade = r.range(.86f, 1.12f), dirt = r.range(.5f, 1.35f);
            for (float s : {-1.f, 1.f}) {
                // Hat rails saddle the tube under the long module frames.
                float rx = x + s * (wide * .5f - .026f);
                rails.box({rx, 0, lift - .014f}, {.03f, 1.34f, .026f}, zinc, .003f);
                rails.box({rx, 0, lift - .028f}, {.05f, .3f, .01f}, zinc, 0);
                for (float y : {-.55f, .55f}) bolt(rails, {rx, y, lift - .028f}, -Z, .0085f);
            }
            if (env.wind_damage > .5f && r.chance((env.wind_damage - .5f) * .6f)) continue;
            InstanceState st;
            st.tint_scale = Vec3(shade);
            st.weathering = wear * dirt;
            g.add(table * at({x, dy, lift}) * Mat4::rotation_x(twist) * Mat4::rotation_y(roll), st);
        }
        asset.instances.push_back(std::move(g));

        auto tube_kit = group("Torque tube", rack, at(Z * axle));
        float reach = half + .16f;
        for (float s : {-1.f, 1.f}) {
            tube_kit.lathe({{tube_r - .004f, .1f}, {tube_r, .1f}, {tube_r, reach}, {tube_r - .004f, reach}, {tube_r - .004f, reach - .3f}, {0, reach - .3f}},
                           zinc, 32, {}, X * s);
            // Swaged field splices.
            for (float x : {4.9f})
                if (x < reach) {
                    tube_kit.lathe({{tube_r, x - .19f}, {tube_r + .005f, x - .18f}, {tube_r + .005f, x + .18f}, {tube_r, x + .19f}}, dull, 32, {}, X * s);
                    for (float d : {-.12f, -.05f, .05f, .12f})
                        for (float side : {-1.f, 1.f}) bolt(tube_kit, {s * (x + d), side * (tube_r + .005f), 0}, Y * side, .011f);
                }
        }
        for (int i = 0; i < modules; i++)
            for (float s : {-1.f, 1.f}) {
                Mat4 band = table * at({station(i) + s * (wide * .5f - .026f), 0, 0});
                auto k = group("U-bolts", rack, band);
                Path u;
                for (int j = 0; j <= 10; j++) {
                    float a = kPi + kPi * j / 10;
                    u.push_back({0, (tube_r + .005f) * std::cos(a), (tube_r + .005f) * std::sin(a)});
                }
                u.insert(u.begin(), {0, -tube_r - .005f, lift - .02f});
                u.push_back({0, tube_r + .005f, lift - .02f});
                k.pipe(u, .005f, zinc, 0, 6);
            }
    }

    // Hot-rolled wide-flange pile standing on its driven tip.
    void pile(float x, float top, uint64_t key) {
        Rng r(seed.child("pile", key));
        float lean = r.normal(0, .004f), turn = r.normal(0, .02f), sink = r.range(-.02f, .02f);
        auto k = group("H-pile", piles, at({x, 0, sink}) * Mat4::rotation_y(lean) * Mat4::rotation_z(turn));
        k.box({0, 0, top * .5f - 1.1f}, {.006f, .142f, top + 2.2f}, zinc, 0);
        for (float s : {-1.f, 1.f}) k.box({0, s * .0735f, top * .5f - 1.1f}, {.1f, .0065f, top + 2.2f}, zinc, .001f);
        for (float s : {-1.f, 1.f})
            for (float y : {-.035f, .035f}) k.box({s * .0045f, y, top - .16f}, {.006f, .022f, .1f}, dull, 0);
        // Soil heaves around the flange during driving, then crusts over.
        Mesh mound = revolve({{.34f, -.05f}, {.27f, .006f}, {.17f, .024f}, {.05f, .034f}, {0, .034f}}, 26, mat_id(B::SierraSoil), gravel);
        for (auto& p : mound.positions) {
            float n = gradient_noise(p * 9 + Vec3{x, 0, 3});
            p.z += .016f * n;
            p.x *= 1 + .3f * n;
        }
        geom_ops::compute_normals(mound);
        k.add(mound);
    }

    void bearing(float x) {
        auto k = group("Bearing and saddle", rack, at({x, 0, axle}));
        k.lathe({{tube_r + .004f, -.032f}, {tube_r + .04f, -.032f}, {tube_r + .044f, -.028f}, {tube_r + .044f, .028f}, {tube_r + .04f, .032f}, {tube_r + .004f, .032f}},
                dull, 32, {}, X);
        k.lathe({{tube_r, -.045f}, {tube_r + .02f, -.045f}, {tube_r + .02f, .045f}, {tube_r, .045f}}, motor, 24, {}, X);
        for (float s : {-1.f, 1.f}) {
            k.box({0, s * .088f, -.18f}, {.075f, .008f, .29f}, zinc, .002f);
            k.box({0, s * .108f, -.035f}, {.07f, .045f, .01f}, zinc, 0);
            for (float z : {-.12f, -.2f, -.28f}) bolt(k, {0, s * .092f, z}, Y * s, .012f);
        }
    }

    void damper(float x, float side) {
        auto k = group("End damper", drive, at({x, 0, axle}));
        Vec3 up = Vec3{0, std::cos(tilt), -std::sin(tilt)} * (side * .62f), foot{.075f, 0, -.95f};
        up.x = .075f;
        k.bar({.075f, 0, 0}, up, .012f, .05f, zinc, .002f);
        Vec3 mid = lerp(foot, up, .55f);
        k.rod(foot, mid, .026f, motor, 14);
        k.rod(mid, up, .011f, alu, 10);
        for (Vec3 p : {foot, up}) k.lathe({{0, -.022f}, {.03f, -.022f}, {.03f, .022f}, {0, .022f}}, dull, 14, p, X);
        k.box({.04f, 0, -.95f}, {.09f, .06f, .06f}, zinc, .003f);
    }

    void actuator() {
        auto k = group("Slew drive", drive, at(Z * axle));
        // The worm wheel turns about the torque tube between twin flanges.
        k.lathe({{0, -.075f}, {.145f, -.075f}, {.16f, -.062f}, {.16f, .062f}, {.145f, .075f}, {0, .075f}}, gear, 48, {}, X);
        for (float s : {-1.f, 1.f}) {
            k.lathe({{0, .075f}, {.115f, .075f}, {.115f, .092f}, {0, .092f}}, dull, 36, {}, X * s);
            bolt_circle(k, X * (s * .092f), X * s, .096f, 12, .0085f);
        }
        k.lathe({{0, -.23f}, {.05f, -.23f}, {.062f, -.2f}, {.062f, .2f}, {.05f, .23f}, {0, .23f}}, gear, 24, {0, 0, -.155f}, Y);
        k.lathe({{0, .23f}, {.055f, .23f}, {.055f, .33f}, {.046f, .34f}, {.046f, .56f}, {.04f, .575f}, {0, .575f}}, motor, 24, {0, 0, -.155f}, Y);
        for (int i = 0; i < 10; i++) {
            Vec3 d = radial(kTwoPi * i / 10, .047f);
            k.box({d.x, .455f, -.155f + d.y}, {.007f, .19f, .007f}, motor, 0);
        }
        k.box({0, 0, -.25f}, {.2f, .3f, .018f}, zinc, .002f);
        k.box({0, 0, -.33f}, {.13f, .13f, .16f}, zinc, .002f);
        for (float x : {-.08f, .08f})
            for (float y : {-.12f, .12f}) bolt(k, {x, y, -.241f}, Z, .012f);

        // Self-powered controller on the sunny side of the central pile.
        auto c = group("Tracker controller", drive, at({0, .16f, .93f}));
        c.box({0, .04f, 0}, {.32f, .15f, .42f}, box, .012f);
        c.box({0, .122f, 0}, {.29f, .02f, .39f}, box, .008f);
        c.box({0, -.045f, 0}, {.26f, .02f, .52f}, zinc, 0);
        c.box({-.06f, .134f, .1f}, {.12f, .003f, .08f}, yellow, 0);
        c.in(facing({-.06f, .1365f, .1f}, Y)).text("DC", .05f, ink);
        c.box({.08f, .134f, .11f}, {.06f, .004f, .045f}, ink, 0);
        c.lathe({{.013f, 0}, {.013f, .03f}, {.006f, .035f}, {.005f, .17f}, {0, .172f}}, ink, 12, {.11f, .06f, .21f});
        for (float x : {-.09f, 0.f, .09f}) c.lathe({{.014f, 0}, {.014f, .035f}, {0, .035f}}, ink, 10, {x, .04f, -.21f}, -Z);
        c.pipe({{0, .04f, -.24f}, {0, .04f, -.4f}, {.05f, .13f, -.34f}, {.05f, .2f, .2f}, {0, .3f, .45f}}, .009f, rubber, .08f, 8);
    }

    void electrical() {
        CurveSet c;
        c.name = "PV string leads";
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = rubber;
        c.part = wiring;
        Mat4 table = at(Z * axle) * Mat4::rotation_z(kPi) * Mat4::rotation_x(tilt);
        Rng r(seed.child("leads"));
        for (int i = 0; i < modules; i++) {
            float x = station(i), sag = r.range(.05f, .13f), reach = i + 1 < modules && i != modules / 2 - 1 ? wide : .3f;
            for (float s : {-1.f, 1.f}) {
                Path p{{x + s * .36f, 0, lift + .01f}, {x + s * .42f, .09f, lift - .02f}, {x + s * .47f, .11f, lift - sag}, {x + s * .5f, .085f, -.03f}};
                for (auto& q : p) q = table.transform_point(q);
                c.add_strand(p, std::vector<float>(p.size(), .0032f));
            }
            Path run;
            for (int j = 0; j <= 5; j++) {
                float t = j / 5.f;
                run.push_back({x - .5f * wide + reach * t, .085f, axle - .055f - sag * .55f * std::sin(kPi * t)});
            }
            c.add_strand(run, std::vector<float>(run.size(), .0055f));
        }
        asset.curves.push_back(std::move(c));

        // Homerun conduit drops into a fused string combiner at the east end.
        float x = half + .85f;
        auto k = group("String combiner", wiring, at({x, 0, 0}));
        for (float s : {-.32f, .32f}) {
            k.box({s, 0, .2f}, {.05f, .05f, 2.6f}, zinc, .003f);
            k.lathe({{.13f, -.3f}, {.13f, .035f}, {.11f, .05f}, {0, .05f}}, mat_id(B::WeatheredConcrete), 20, {s, 0, 0});
        }
        for (float z : {.72f, 1.3f}) k.box({0, .03f, z}, {.84f, .025f, .045f}, zinc, .002f);
        k.box({0, .15f, 1.02f}, {.62f, .22f, .74f}, box, .012f);
        k.box({0, .267f, 1.02f}, {.58f, .016f, .7f}, box, .006f);
        k.box({0, .16f, 1.41f}, {.7f, .3f, .018f}, zinc, .003f);
        k.box({-.14f, .277f, 1.17f}, {.19f, .003f, .14f}, yellow, 0);
        k.in(facing({-.14f, .2795f, 1.17f}, Y)).text("DC", .085f, ink);
        k.box({.18f, .29f, 1.12f}, {.06f, .035f, .16f}, motor, .006f);
        k.rod({.18f, .3f, 1.12f}, {.18f, .3f, 1.26f}, .012f, yellow);
        for (float s : {-.2f, -.1f, .16f}) k.rod({s, .15f, -.35f}, {s, .15f, .67f}, .024f, dull, 14);
        k.pipe({{-.85f + .1f, .05f, axle - .08f}, {-.45f, .08f, axle - .2f}, {-.2f, .15f, axle - .16f}, {-.2f, .15f, 1.4f}}, .02f, rubber, .16f, 10);
    }

    void ground() {
        apron(gravel, {.3f, 0}, {half + 2.1f, 2.35f}, .9f, mat_id(B::GravelRoad), .022f, 0, .13f, .5f);
        CutoutVolume v;
        v.half_extents = {half + 3.4f, 4.6f, 2};
        v.blend_width = 5;
        asset.cutouts.push_back(v);
        float w = half + 4.2f, green = clampf(params.get_float("grass", 1), 0, 3);
        strew(gravel, plants, {-w, -6}, {w, 6}, 21000, 7500, [&](float x, float y) {
            float d = std::max(std::abs(x - .3f) - half - 2.1f, std::abs(y) - 2.35f);
            float clump = .5f + 1.1f * gradient_noise({x * .7f, y * .7f, 4});
            // Runoff from the lower module edge feeds a line of growth.
            float drip = .3f * std::exp(-std::abs(y - 1.05f) * 5);
            return Vec3{.75f * smoothstep(1.1f, -.4f, d) + .14f, green * saturate(clump) * (.42f * smoothstep(-.6f, .7f, d) * smoothstep(3.6f, .9f, d) + .035f * (d < 0) + drip), d < -.5f ? .02f : .002f};
        }, .85f);
    }

    void build() {
        asset.asset_name = "ground_mount_solar_tracker";
        asset.category = "structure.energy";
        start_bolts(rack, zinc);
        array();
        actuator();
        pile(0, axle - .4f, 0);
        int spans = std::max(1, int(std::lround(half / 4.4f)));
        for (int i = 1; i <= spans; i++)
            for (float s : {-1.f, 1.f}) {
                // Stand clear of the module rails near each frame joint.
                float x = s * i * (half - .62f) / spans;
                pile(x, axle - .09f, 2 * i + (s > 0));
                bearing(x);
                if (i == spans) damper(x, s);
            }
        electrical();
        ground();
        auto& t = asset.terrain_hint;
        t.patch_radius = 26;
        t.slope_deg = .8f;
        t.relief_amplitude = .22f;
        t.ground_material = t.accent_material = mat_id(B::SierraSoil);
        t.accent_radius = 9;
        t.grass_density = 1.3f * (1 - .95f * env.burn_severity);
        t.preferred_target_z = 1.1f;
        t.preferred_camera_dist = 18;
        close(modules * 32.5 + 2 * half * 21 + 7 * 62 + 160);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    Tracker t{{out, seed, env, params}};
    t.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("ground_mount_solar_tracker", "structure.energy",
                    "Single-axis utility photovoltaic tracker row with slew drive and bifacial monocrystalline modules", generate)
