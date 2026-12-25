#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <map>
#include <string>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using Kind = CutoutVolume::Kind;
using Path = std::vector<Vec3>;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[] = {-1.f, 1.f};

Mat4 at(Vec3 p) { return Mat4::translation(p); }
Vec3 radial(float a, float r = 1, float z = 0) { return {r * std::cos(a), r * std::sin(a), z}; }
// Local +Z follows the direction and local +Y stays as near vertical as it can.
Mat4 facing(Vec3 p, Vec3 n) {
    n = normalize(n);
    Vec3 x = std::abs(n.z) > .999f ? X : normalize(cross(Z, n));
    return Mat4::from_basis(x, cross(n, x), n, p);
}
// Unit pulse along the lines s = k * pitch.
float crease(float s, float pitch, float width) {
    return 1 - smoothstep(.25f * width, width, std::abs(std::remainder(s, pitch)));
}
// Resample a polyline so no step exceeds the given length. Corners survive.
template <class V> std::vector<V> dense(const std::vector<V>& p, float step) {
    std::vector<V> q{p.front()};
    for (size_t i = 1; i < p.size(); ++i) {
        int n = std::max(1, int(std::ceil(length(p[i] - p[i - 1]) / step)));
        for (int k = 1; k <= n; ++k) q.push_back(p[i - 1] + (p[i] - p[i - 1]) * (float(k) / n));
    }
    return q;
}
// Replace each corner by a circular elbow of the given centreline radius.
Path fillet(const Path& p, float bend, int steps = 6) {
    Path q{p.front()};
    for (size_t i = 1; i + 1 < p.size(); ++i) {
        Vec3 a = p[i] - p[i - 1], b = p[i + 1] - p[i];
        float la = length(a), lb = length(b);
        Vec3 u = a / la, v = b / lb;
        float c = clampf(dot(u, v), -1, 1);
        if (c > .9996f) {
            q.push_back(p[i]);
            continue;
        }
        float half = .5f * std::acos(c);
        float cut = std::min(bend * std::tan(half), .49f * std::min(la, lb)), r = cut / std::tan(half);
        Vec3 w = normalize(v - u * c), start = p[i] - u * cut;
        for (int k = 0; k <= steps; ++k) {
            float t = 2 * half * k / steps;
            q.push_back(start + w * (r * (1 - std::cos(t))) + u * (r * std::sin(t)));
        }
    }
    q.push_back(p.back());
    return q;
}
// Round section along a polyline with a transported frame and square ends.
Mesh hose(const Path& p, float r, int n, MaterialId mat, PartId part) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    Vec3 side;
    float run = 0;
    for (size_t j = 0; j < p.size(); ++j) {
        Vec3 d = normalize((j + 1 < p.size() ? normalize(p[j + 1] - p[j]) : Vec3{}) +
                           (j ? normalize(p[j] - p[j - 1]) : Vec3{}));
        side = j ? normalize(side - d * dot(side, d)) : Basis::from_normal(d).tangent;
        Vec3 over = cross(d, side);
        if (j) run += length(p[j] - p[j - 1]);
        for (int i = 0; i <= n; ++i) {
            float a = kTwoPi * i / n;
            Vec3 o = side * std::cos(a) + over * std::sin(a);
            uint32_t k = m.positions.size(), up = k + n + 1;
            m.positions.push_back(p[j] + o * r);
            m.normals.push_back(o);
            m.uvs.push_back({a * r, run});
            if (i < n && j + 1 < p.size()) m.indices.insert(m.indices.end(), {k, k + 1, up + 1, k, up + 1, up});
        }
    }
    for (int end = 0; end < 2; ++end) {
        uint32_t ring = end ? uint32_t((p.size() - 1) * (n + 1)) : 0, k = m.positions.size();
        Vec3 d = end ? normalize(p.back() - p[p.size() - 2]) : normalize(p[0] - p[1]);
        for (int i = 0; i < n; ++i) {
            m.positions.push_back(m.positions[ring + i]);
            m.normals.push_back(d);
            m.uvs.push_back({});
            if (i > 1) m.indices.insert(m.indices.end(), {k, k + (end ? i - 1 : i), k + (end ? i : i - 1)});
        }
    }
    return m;
}
// Turned section in (radius, height). Upward runs face out, downward runs face the axis.
Mesh lathe(const std::vector<Vec2>& s, int n, MaterialId mat, PartId part, bool smooth = false, float from = 0,
           float to = kTwoPi) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    auto slope = [&](size_t j) {
        Vec2 d = s[j + 1] - s[j];
        float l = std::max(1e-9f, length(d));
        return Vec2{d.y / l, -d.x / l};
    };
    for (size_t j = 0; j + 1 < s.size(); ++j) {
        Vec2 low = slope(j), high = low;
        if (smooth && j) low = low + slope(j - 1);
        if (smooth && j + 2 < s.size()) high = high + slope(j + 1);
        for (int e = 0; e < 2; ++e)
            for (int i = 0; i <= n; ++i) {
                Vec2 q = s[j + e], w = e ? high : low;
                float a = lerpf(from, to, float(i) / n);
                uint32_t k = m.positions.size(), up = k + n + 1;
                m.positions.push_back(radial(a, q.x, q.y));
                m.normals.push_back(normalize(radial(a, w.x, w.y)));
                m.uvs.push_back({a, q.y});
                if (!e && i < n) m.indices.insert(m.indices.end(), {k, k + 1, up + 1, k, up + 1, up});
            }
    }
    return m;
}
struct Skin {
    Vec3 p;
    Vec4 c; // Linear RGB and 850 nm reflectance.
    float wear = 0, damp = 0;
    bool keep = true;
};
// Sampled surface carrying its own reflectance. The normal follows du x dv.
// Quads whose corners are all dropped leave a hole.
template <class F> Mesh sheet(const char* name, MaterialId mat, PartId part, int nu, int nv, bool loop, F f) {
    Mesh m;
    m.name = name;
    m.default_material = mat;
    m.default_part = part;
    std::vector<char> keep;
    uint32_t w = nu + 1;
    for (int j = 0; j <= nv; ++j)
        for (int i = 0; i <= nu; ++i) {
            Skin s = f(loop && i == nu ? 0.f : float(i) / nu, float(j) / nv);
            m.positions.push_back(s.p);
            m.vertex_albedo.push_back(s.c);
            SurfaceAttrs a;
            a.wear = s.wear;
            a.moisture = s.damp;
            m.attrs.push_back(a);
            keep.push_back(s.keep);
        }
    for (int j = 0; j < nv; ++j)
        for (int i = 0; i < nu; ++i) {
            uint32_t a = j * w + i, b = a + 1, d = a + w, c = d + 1;
            if (keep[a] + keep[b] + keep[c] + keep[d] == 0) continue;
            m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
        }
    geom_ops::compute_normals(m);
    for (int j = 0; loop && j <= nv; ++j) {
        Vec3 &a = m.normals[j * w], &b = m.normals[j * w + nu];
        a = b = normalize(a + b);
    }
    return m;
}
// Turned surface with painted reflectance. The profile runs like lathe().
template <class F>
Mesh turned(const char* name, MaterialId mat, PartId part, const std::vector<Vec2>& s, int n, F paint) {
    return sheet(name, mat, part, n, int(s.size()) - 1, true, [&](float u, float v) {
        Vec2 q = s[std::lround(v * (s.size() - 1))];
        float a = kTwoPi * u;
        return paint(radial(a, q.x, q.y), a);
    });
}
// Shading derives the tangent from the normal, and nothing here is textured.
void trim(Mesh& m) {
    m.tangents = {};
    m.uvs = {};
    m.positions.shrink_to_fit();
    m.normals.shrink_to_fit();
    m.attrs.shrink_to_fit();
    m.indices.shrink_to_fit();
    m.vertex_albedo.shrink_to_fit();
    m.face_parts.shrink_to_fit();
    m.face_materials.shrink_to_fit();
}

// Fabrication frame: one mesh, one finish, one semantic part, one local origin.
struct Rig {
    Mesh& mesh;
    MaterialId mat;
    PartId part;
    Mat4 frame{};
    Rig in(const Mat4& f) const { return {mesh, mat, part, frame * f}; }
    Rig to(float x, float y, float z) const { return in(at({x, y, z})); }
    Rig of(MaterialId m) const { return {mesh, m, part, frame}; }
    Rig as(PartId p) const { return {mesh, mat, p, frame}; }
    void add(const Mesh& m, float tint = 0) const { geom_ops::append_mesh(mesh, m, frame, tint); }
    void box(Vec3 c, Vec3 size, float bevel = 0, float tint = 0) const {
        in(at(c)).add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), tint);
    }
    void drum(float r0, float r1, float lo, float hi, int n = 20) const {
        to(0, 0, lo).add(geom_ops::make_cylinder(r0, r1, hi - lo, n, 1, mat, part));
    }
    void rod(Vec3 a, Vec3 b, float r, int n = 8) const { in(facing(a, b - a)).drum(r, r, 0, length(b - a), n); }
    // Rectangular bar, w across and h along the up direction.
    void bar(Vec3 a, Vec3 b, float w, float h, Vec3 up = Z) const {
        Vec3 u = normalize(b - a), v = cross(up, u);
        v = length_sq(v) > 1e-6f ? normalize(v) : Y;
        in(Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f)).box({}, {length(b - a), w, h});
    }
    void pipe(const Path& p, float r, float bend = 0, int n = 14) const {
        add(hose(bend > 0 ? fillet(p, bend) : p, r, n, mat, part));
    }
    void hoop(float r, float thick, int n = 40, int m = 8) const {
        std::vector<Vec2> s;
        for (int i = 0; i <= m; ++i)
            s.push_back({r + thick * std::cos(kTwoPi * i / m), thick * std::sin(kTwoPi * i / m)});
        add(lathe(s, n, mat, part, true));
    }
    void turn(const std::vector<Vec2>& s, int n, bool smooth = false, float a = 0, float b = kTwoPi) const {
        add(lathe(s, n, mat, part, smooth, a, b));
    }
    // Bolted pipe flange pair centred on the origin with its bore along local Z.
    void flange(float r, float thick = .024f, int bolts = 8) const {
        for (float s : sides) to(0, 0, s > 0 ? .002f : -thick - .002f).drum(r * 1.42f, r * 1.42f, 0, thick, 28);
        for (int i = 0; i < bolts; ++i) {
            Vec3 p = radial(kTwoPi * (i + .5f) / bolts, r * 1.22f);
            to(p.x, p.y, 0).drum(.011f, .011f, -thick - .016f, thick + .016f, 6);
        }
    }
    // Post-and-rail guard on a deck-level path. Posts are pitched evenly by arc length.
    void guard(const Path& p, float pitch = 1.5f, float kick = .1f, float high = 1.07f, float r = .021f) const {
        Path top, mid;
        float total = 0;
        for (size_t i = 0; i < p.size(); ++i) {
            top.push_back(p[i] + Z * high);
            mid.push_back(p[i] + Z * (high * .54f));
            if (i) total += length(p[i] - p[i - 1]);
        }
        pipe(top, r, 0, 10);
        pipe(mid, r * .86f, 0, 8);
        bool closed = length(p.front() - p.back()) < .01f;
        int n = std::max(1, int(std::ceil(total / pitch)));
        float walked = 0;
        size_t j = 1;
        for (int k = 0; k <= n - closed; ++k) {
            float s = total * k / n;
            while (j + 1 < p.size() && walked + length(p[j] - p[j - 1]) < s) walked += length(p[j] - p[j - 1]), ++j;
            Vec3 d = p[j] - p[j - 1], foot = p[j - 1] + d * saturate((s - walked) / length(d));
            rod(foot, foot + Z * high, r, 8);
            in(facing(foot, Z)).box({0, 0, .005f}, {.11f, .11f, .01f});
        }
        for (size_t i = 1; kick > 0 && i < p.size(); ++i)
            bar(p[i - 1] + Z * (kick * .5f + .012f), p[i] + Z * (kick * .5f + .012f), .006f, kick);
    }
    // Fixed ladder climbing local Z, standing off a face behind it at -Y.
    void ladder(float lo, float hi, float cage = 1e9f) const {
        for (float s : sides) bar({s * .23f, 0, lo}, {s * .23f, 0, hi}, .012f, .062f, Y);
        for (float z = lo + .2f; z < hi - .05f; z += .3f) rod({-.23f, 0, z}, {.23f, 0, z}, .0105f, 6);
        for (float z = cage; z < hi; z += 1.2f) {
            Path ring;
            for (int i = 0; i <= 14; ++i) {
                float t = kPi * i / 14;
                ring.push_back({-.36f * std::cos(t) * (i % 14 ? 1.f : .65f), .73f * std::pow(std::max(0.f, std::sin(t)), .7f), z});
            }
            for (size_t i = 1; i < ring.size(); ++i) bar(ring[i - 1], ring[i], .006f, .05f);
        }
        for (int i = 2; cage < hi && i <= 12; i += 2) {
            float t = kPi * i / 14;
            Vec3 p{-.355f * std::cos(t), .72f * std::pow(std::max(0.f, std::sin(t)), .7f), 0};
            bar(p + Z * cage, p + Z * hi, .035f, .006f, normalize(p));
        }
    }
    // Valve handwheel in the local XY plane.
    void wheel(float r) const {
        hoop(r, r * .075f, 28, 6);
        for (int i = 0; i < 4; ++i) rod({}, radial(kTwoPi * i / 4, r), r * .055f, 6);
        drum(r * .17f, r * .17f, -.02f, .025f, 12);
    }
    // Flanged gate valve on a run along local X, with its stem up local Z.
    void valve(float r, MaterialId trimmed) const {
        auto run = in(Mat4::rotation_y(kHalfPi));
        run.turn({{r * 1.05f, -1.5f * r}, {r * 1.32f, -.7f * r}, {r * 1.32f, .7f * r}, {r * 1.05f, 1.5f * r}}, 22,
                 true);
        for (float s : sides) run.to(0, 0, s * 1.6f * r).flange(r, .02f);
        turn({{r * .95f, 0}, {r * .95f, 1.7f * r}, {r * 1.2f, 1.7f * r}, {r * 1.2f, 1.95f * r}, {.0f, 1.95f * r}}, 18);
        turn({{r * .5f, 1.95f * r}, {r * .32f, 3.1f * r}, {0, 3.15f * r}}, 14);
        of(trimmed).drum(.016f, .016f, 3 * r, 4.1f * r, 8);
        to(0, 0, 3.6f * r).wheel(std::max(.11f, 1.15f * r));
    }
};

// Everything the site has in common: finishes, stock items, turf and closing work.
struct Site {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    const AssetParams& params;
    float wear = saturate(.6f * env.weathering + .4f * env.age * (.4f + .6f * env.weathering));
    Vec3 phase = Rng(seed.child("weather")).unit_sphere() * 37;
    std::deque<Mesh> shop; // Stable addresses while assemblies are in progress.
    std::map<std::string, uint32_t> stock;
    std::map<uint32_t, InstanceGroup> placed;

    Site(AssetGeometry& a, Seed s, const EnvState& e, const AssetParams& p) : out(a), seed(s), env(e), params(p) {}

    MaterialId finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = out.custom_materials.get(mat_id(B::GalvanizedSteel));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough + .1f * wear;
        m.metallic = metal;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        m.anisotropy = metal > .5f ? .25f : 0;
        m.coat_weight = coat * (1 - .7f * wear);
        m.coat_roughness = .22f;
        m.thermal_emissivity = metal > .5f ? .3f : .9f;
        m.weathering_tint = metal > .5f ? Vec3{.12f, .1f, .078f} : rgb * .35f + Vec3{.05f, .037f, .025f};
        return out.custom_materials.register_material(m);
    }
    MaterialId earthen(const char* name, B from, D detail, Vec3 rgb, float nir, float bump, float scale) {
        auto m = out.custom_materials.get(mat_id(from));
        m.name = name;
        m.micro_detail = detail;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.bump_strength = bump;
        m.bump_scale = scale;
        m.weathering_tint = rgb * .45f + Vec3{.02f, .018f, .01f};
        return out.custom_materials.register_material(m);
    }
    // Stains and biofilm are painted from the hydraulics, so the cast finish itself stays mineral.
    MaterialId concrete =
        earthen("plant_concrete", B::CastConcrete, D::LimeMortar, {.262f, .246f, .212f}, .285f, .15f, 52);
    MaterialId zinc = finish("hot_dip_zinc", {.33f, .35f, .365f}, .27f, .42f, .82f);
    MaterialId alloy = finish("mill_aluminium", {.52f, .53f, .535f}, .46f, .38f, .9f);
    MaterialId steel = finish("mill_steel", {.105f, .103f, .1f}, .14f, .5f, .62f);
    MaterialId black = finish("black_enamel", {.022f, .022f, .023f}, .035f, .52f);
    MaterialId panel = finish("cabinet_grey", {.42f, .43f, .42f}, .44f, .45f, 0, .2f);
    MaterialId drive = finish("machine_blue", {.028f, .098f, .2f}, .19f, .42f, 0, .3f);

    Rig group(const char* name, MaterialId mat, PartId part) {
        auto& m = shop.emplace_back();
        m.name = name;
        return {m, mat, part};
    }
    void place(uint32_t id, const Mat4& xf, const InstanceState& st = {}) {
        placed[id].prototype_index = id;
        placed[id].add(xf, st);
    }
    // Build a stock item the first time it is asked for.
    template <class F> uint32_t item(const std::string& key, MaterialId mat, PartId part, F make) {
        auto it = stock.find(key);
        if (it != stock.end()) return it->second;
        Prototype p;
        p.name = key;
        p.meshes.emplace_back().name = key;
        make(Rig{p.meshes.back(), mat, part});
        return stock[key] = out.add_prototype(std::move(p));
    }
    // Anchor stud with washer and nut, axis along the normal.
    void bolt(Vec3 p, Vec3 n, float r, PartId part, bool corroded) {
        uint32_t id = item("Anchor stud", zinc, part, [](Rig a) {
            a.drum(2, 2, 0, .3f, 14);
            a.drum(1.6f, 1.6f, .3f, 1.6f, 6);
            a.drum(.85f, .85f, 1.6f, 2.7f, 8);
        });
        InstanceState st;
        st.part_override = part;
        if (corroded) st.material_override = mat_id(B::RustedSteel);
        place(id, facing(p, n) * Mat4::scale(r), st);
    }
    // Metres inside an irregular, rounded property edge.
    float margin(float x, float y, Vec2 c, Vec2 half) const {
        Vec3 q = phase + Vec3{x, y, 0};
        float u = std::abs(x - c.x) / half.x, v = std::abs(y - c.y) / half.y;
        float d = std::pow(u * u * u * u + v * v * v * v, .25f);
        return (1 - d) * std::min(half.x, half.y) + 2.6f * fbm(q * .22f, 3) + .8f * gradient_noise(q * 1.3f) - .6f;
    }
    float dormancy() const { return std::max(smoothstep(.2f, .06f, env.season), smoothstep(.78f, .96f, env.season)); }
    // Mown fescue. keep(x, y) gives cover in 0..1, level(x, y) the finished grade.
    template <class Keep, class Level>
    void turf(PartId part, Vec2 c, Vec2 half, float density, Keep keep, Level level) {
        float dry = saturate(.07f + .62f * dormancy() + .12f * (1 - env.moisture));
        std::array<uint32_t, 4> beds;
        for (int i = 0; i < 4; ++i) {
            Prototype p;
            p.name = i == 3 ? "Unmown fringe" : "Turf";
            p.curves.resize(2);
            for (int j = 0; j < 2; ++j) {
                p.curves[j].part = part;
                p.curves[j].material = mat_id(j ? B::DryGrass : B::LiveGrass);
            }
            for (int k = 0; k < (i == 3 ? 90 : 210); ++k) {
                Rng r(seed.child("turf", i).child("blade", k));
                Vec2 d = r.disk();
                float h = i == 3 ? r.range(.09f, .3f) : r.range(.035f, .085f);
                float bend = r.range(.2f, .95f), w = r.range(.0013f, .0028f), tint = r.range(-.85f, .8f);
                bool dead = r.chance(dry + (i == 3 ? .2f : 0));
                Vec3 root = Vec3{d.x, d.y, 0} * (i == 3 ? .09f : .25f) - Z * .012f,
                     bow = (radial(k * 2.39996f) + X * .2f) * (h * bend);
                Vec3 tip = root + Z * (h * (1 - .33f * bend)) + bow;
                p.curves[dead].add_strand(
                    {root, root + Z * (h * .5f) + bow * .16f, root + Z * (h * .84f) + bow * .6f, tip},
                    {w, w * .95f, w * .6f, .00015f}, tint);
            }
            beds[i] = out.add_prototype(std::move(p));
        }
        for (int i = 0; i < int(4 * half.x * half.y * density); ++i) {
            Rng r(seed.child("sod", i));
            float x = c.x + r.range(-half.x, half.x), y = c.y + r.range(-half.y, half.y);
            float spin = r.uniform() * kTwoPi, pick = r.uniform(), size = r.range(.8f, 1.25f),
                  hue = r.range(-.14f, .14f);
            int kind = r.range_int(0, 2);
            float patchy =
                gradient_noise(phase + Vec3{x, y, 0} * .8f) + .5f * gradient_noise(phase + Vec3{x, y, 0} * .23f);
            float cover = keep(x, y) * smoothstep(.2f, 6.5f, margin(x, y, c, half));
            if (pick > cover * (1 + .4f * patchy) || r.chance(.95f * env.burn_severity)) continue;
            if (r.chance(.02f + .2f * smoothstep(.9f, .5f, keep(x, y)))) kind = 3;
            hue += .25f * patchy;
            InstanceState st;
            st.tint_scale = Vec3{1.02f + hue, 1.06f + .3f * hue, .92f} * (.98f + .22f * patchy);
            place(beds[kind],
                  at({x, y, level(x, y)}) * Mat4::rotation_z(spin) *
                      Mat4::scale(
                          {1.1f, 1.1f, size * (1 + .3f * patchy) * (.45f + .55f * cover) * (1 - .6f * env.snow_load)}),
                  st);
        }
    }
    // Angular aggregate, six stock shapes at unit radius.
    std::array<uint32_t, 6> stones(PartId part, int detail, B mat) {
        std::array<uint32_t, 6> ids;
        for (int i = 0; i < 6; ++i) {
            RockOptions o;
            o.part = part;
            o.subdivisions = detail;
            o.material = mat_id(mat);
            Prototype p;
            p.name = "Crushed stone";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", i), Vec3(1), o));
            ids[i] = out.add_prototype(std::move(p));
        }
        return ids;
    }
    // Loose surface of a crushed-stone apron. keep(x, y) gives cover in 0..1.
    template <class Keep> void gravel(PartId part, Vec2 c, Vec2 half, int count, float z, Keep keep) {
        auto ids = stones(part, 1, B::GravelRoad);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("screening", i));
            float x = c.x + r.range(-half.x, half.x), y = c.y + r.range(-half.y, half.y), t = r.uniform();
            float size = .009f + .032f * t * t * t, spin = r.uniform() * kTwoPi, tilt = r.range(-.5f, .5f),
                  tone = r.range(.45f, 1.35f);
            int kind = r.range_int(0, 5);
            if (!r.chance(keep(x, y))) continue;
            InstanceState st;
            st.tint_scale = Vec3{tone, tone * .985f, tone * r.range(.9f, 1.08f)};
            place(ids[kind],
                  at({x, y, z + size * .25f}) * Mat4::rotation_z(spin) * Mat4::rotation_y(tilt) *
                      Mat4::scale({size, size * .78f, size * .62f}),
                  st);
        }
    }
    // Finished grade over the graded pad: grass, crushed stone and the worn edge between.
    // stone(x, y) in 0..1, hole(x, y) leaves the footprint of buried structures open.
    template <class Stone, class Hole, class Level>
    void grounds(PartId part, Vec2 c, Vec2 half, float step, Stone stone, Hole hole, Level level) {
        MaterialId mat = earthen("site_grade", B::SierraSoil, D::SoilGravel, {.08f, .08f, .045f}, .3f, .3f, 34);
        float dry = saturate(.12f + .75f * dormancy() + .2f * (1 - env.moisture));
        shop.push_back(sheet(
            "Finished grade", mat, part, int(2 * half.x / step), int(2 * half.y / step), false, [&](float u, float v) {
                Skin s;
                s.p = {c.x + (2 * u - 1) * half.x, c.y + (2 * v - 1) * half.y, 0};
                Vec3 q = phase + s.p;
                float broad = fbm(q * .16f, 4), fine = fbm(q * 1.7f, 3), gap = margin(s.p.x, s.p.y, c, half);
                float k = saturate(stone(s.p.x, s.p.y) + .35f * fine * smoothstep(0, .2f, stone(s.p.x, s.p.y)));
                Vec3 lawn =
                    lerp(Vec3{.052f, .078f, .026f}, {.17f, .142f, .066f}, saturate(dry + .5f * broad + .3f * fine));
                Vec3 bare{.098f, .074f, .048f}, rock = Vec3{.19f, .172f, .143f} * (1 + .3f * fine);
                k *= smoothstep(0, 6, gap);
                float worn = smoothstep(.05f, .5f, k) * smoothstep(.95f, .5f, k) +
                             .5f * smoothstep(.28f, .5f, fine - .4f * broad);
                Vec3 rgb = lerp(lerp(lawn * (1 + .35f * broad), bare, saturate(.75f * worn)), rock, k);
                float nir = lerpf(lerpf(lerpf(.4f, .28f, dry), .17f, saturate(.75f * worn)), .235f, k);
                float fade = smoothstep(0, 4.5f, gap + 1.2f * fine);
                s.c = {lerp(Vec3{.092f, .091f, .043f} * (1 + .3f * fine), rgb, fade), lerpf(.37f, nir, fade)};
                s.c = lerp4(s.c, {.024f, .022f, .02f, .03f}, .85f * env.burn_severity * (1 - k));
                s.p.z =
                    level(s.p.x, s.p.y) + lerpf(-.05f, .018f + .012f * fine, smoothstep(-.3f, 1.2f, gap + .5f * fine));
                s.keep = gap > -1.5f && !hole(s.p.x, s.p.y);
                return s;
            }));
    }
    static float flat(float, float) { return 0; }
    static Vec4 lerp4(Vec4 a, Vec4 b, float t) { return a + (b + a * -1.f) * t; }
    CutoutVolume& pad(Vec3 centre, Vec3 half, float level, float blend, B mat) {
        CutoutVolume c;
        c.center = centre;
        c.half_extents = half;
        c.target_z = level;
        c.blend_width = blend;
        c.surface_material = mat_id(mat);
        out.cutouts.push_back(c);
        return out.cutouts.back();
    }
    void terrain(float patch, float dist, float target) {
        auto& h = out.terrain_hint;
        h.relief_amplitude = .05f;
        h.slope_deg = 0;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = 3;
        h.patch_radius = patch;
        h.scatter_grass = false;
        h.preferred_camera_dist = dist;
        h.preferred_target_z = target;
    }
    // Bake exposure over the assembled site, then release build-time slack.
    // The frame covers the works. Surrounding turf does not drive the camera.
    void close(AABB frame, double mass) {
        for (auto& m : shop)
            if (!m.empty()) out.meshes.push_back(std::move(m));
        for (auto& [id, g] : placed)
            if (g.count()) out.instances.push_back(std::move(g));
        for (auto& m : out.meshes) trim(m);
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes) trim(m);
        geom_ops::populate_surface_attrs(out);
        auto settle = [&](Mesh& m) {
            for (auto& a : m.attrs) a.wear = saturate(a.wear + wear * (.12f + .3f * (1 - a.ao)));
        };
        for (auto& m : out.meshes) {
            settle(m);
            // Snow lands by sky exposure, and moving process water melts it.
            if (env.snow_load > 0 && out.parts.at(m.default_part).semantic_class.starts_with("water."))
                for (auto& a : m.attrs) a.sky_exposure = 0;
        }
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes) settle(m);
        out.bounds = frame;
        out.estimated_mass_kg = mass;
    }
};

// Multi-column "tin man" tank of the 1950s: riveted practice carried into welded plate.
// Six battered legs, two strut tiers and rod bracing share the load with a wet riser.
struct Tower : Site {
    using Site::Site;
    float tall = clampf(params.get_float("height", 34), 20, 60);
    float R = .5f * clampf(params.get_float("tank_diameter", 11.2f), 7, 18);
    int legs = std::clamp(int(std::round(params.get_float("legs", 6))), 4, 10);
    float apex = tall - 1.65f, eave = apex - .44f * R, spring = eave - .8f * R, bowl = spring - .56f * R;
    float balcony = spring + .12f, riser = .15f * R, spread = R * 1.33f, pier = .56f, tube = .32f;
    float tier[4] = {pier + .1f, pier + (balcony - pier) * .345f, pier + (balcony - pier) * .68f, balcony - .32f};
    PartId tank = out.register_part("Tank shell and bowl", "water_tower.tank");
    PartId roof = out.register_part("Conical roof", "water_tower.roof");
    PartId column = out.register_part("Tubular legs", "water_tower.leg");
    PartId brace = out.register_part("Struts and rod bracing", "water_tower.bracing");
    PartId stem = out.register_part("Insulated riser", "water_tower.riser");
    PartId walk = out.register_part("Balcony", "water_tower.balcony");
    PartId rail = out.register_part("Balcony railing", "infrastructure.barrier");
    PartId climb = out.register_part("Caged ladder", "water_tower.ladder");
    PartId lamp = out.register_part("Aviation beacon and vent", "water_tower.beacon");
    PartId base = out.register_part("Piers and valve vault", "water_tower.foundation");
    PartId plumbing = out.register_part("Overflow and yard piping", "water_tower.pipe");
    PartId fence = out.register_part("Chain-link compound", "infrastructure.fence");
    PartId grade = out.register_part("Grounds", "ground.lawn");
    PartId chips = out.register_part("Stone compound", "ground.gravel");
    PartId grass = out.register_part("Rough grass", "vegetation.grass");
    Vec3 blue = clamp(
        Vec3{params.get_float("tank_r", .33f), params.get_float("tank_g", .47f), params.get_float("tank_b", .56f)},
        .02f, .75f);
    Vec3 white{.575f, .59f, .575f};
    MaterialId coat = finish("tank_enamel", {.5f, .54f, .56f}, .52f, .4f, 0, .3f);
    MaterialId frost = finish("structure_white", white, .55f, .45f, 0, .22f);
    MaterialId red = finish("beacon_red_lens", {.42f, .018f, .012f}, .5f, .12f, 0, .9f);

    // Leg axis at height z. The columns rake inward to meet the shell at the balcony.
    Vec3 leg(int i, float z) const {
        float t = (z - pier) / (balcony - pier);
        return radial(kTwoPi * (i + .5f) / legs, lerpf(spread, R + .04f, t), z);
    }
    // Roof plate height at radius r.
    float slope(float r) const { return lerpf(eave + .22f, apex - .06f, (R - .3f - r) / (R - .72f)); }
    Mat4 along(int i, float z) const {
        Vec3 a = normalize(leg(i, balcony) - leg(i, pier)), r = radial(kTwoPi * (i + .5f) / legs);
        Vec3 y = normalize(r - a * dot(r, a));
        return Mat4::from_basis(cross(y, a), y, a, leg(i, z));
    }

    // Coating breakdown shared by every painted plate: s metres around, h metres up.
    Vec4 paint(Vec3 rgb, Vec3 p, float s, float h, float under, float seam) const {
        Vec3 q = phase + p;
        float cloud = fbm(q * .45f, 4),
              run = gradient_noise({s * 3.1f, h * .22f, phase.x}) + .5f * gradient_noise({s * 11, h * .5f, phase.y});
        float chalk = wear * smoothstep(-.2f, .5f, cloud) * (1 - under),
              mould = wear * under * smoothstep(-.3f, .5f, run + .7f * cloud);
        float scab = wear * smoothstep(.47f, .62f, fbm(q * 2.7f, 5) + .2f * seam);
        float bleed = wear * smoothstep(.3f, .75f, gradient_noise({s * 7.3f, h * .3f, phase.z}) + .3f * seam);
        Vec3 c = rgb * (1 + .07f * cloud + .035f * gradient_noise(q * 6));
        c = lerp(c, Vec3(luminance(c)) * 1.18f + Vec3(.03f), .32f * chalk);
        c = lerp(c, {.105f, .115f, .1f}, .5f * mould + .16f * wear * smoothstep(.15f, .7f, run));
        c = lerp(c, {.3f, .165f, .085f}, .32f * bleed);
        c = lerp(c * (1 - .16f * seam), {.15f, .062f, .027f}, scab);
        return {c, luminance(c) * lerpf(.98f, 1.25f, saturate(scab + bleed))};
    }

    void vessel() {
        std::vector<Vec2> s;
        float low = std::acos((riser + .1f) / R);
        for (int i = 0; i <= 60; ++i) {
            float t = low * (1 - i / 60.f);
            s.push_back({R * std::cos(t), spring - (spring - bowl) * std::sin(t) / std::sin(low)});
        }
        auto shell = dense<Vec2>({{R, spring}, {R, eave}}, .1f);
        s.insert(s.end(), shell.begin() + 1, shell.end());
        shop.push_back(turned("Tank shell", coat, tank, s, 440, [&](Vec3 p, float a) {
            float around = a * R, up = p.z - spring;
            bool belly = up < 0;
            // Butt welds: vertical seams break joint from ring to ring.
            float ring = std::floor(up / 1.5f), width = kTwoPi * R / 14;
            float seam =
                std::max(crease(up, 1.5f, .035f), crease(around + (int(ring) % 2 ? .5f * width : 0), width, .035f));
            float under = belly ? smoothstep(0, -.6f * (spring - bowl), up) : 0;
            float band = smoothstep(.02f, -.02f, std::abs(up - .5f * (eave - spring)) - .28f * (eave - spring));
            Vec4 c = paint(lerp(lerp(blue, blue * .93f, float(int(ring) & 1)), white, belly ? 1.f : 1 - band), p,
                           around, p.z, under, seam);
            p += radial(a) * (.006f * seam + .008f * gradient_noise(phase + p * .6f));
            return Skin{p, c, .3f * under};
        }));
        // Cone with a rolled knuckle and drip edge.
        auto cone = dense<Vec2>({{R, eave - .1f},
                                 {R + .13f, eave - .1f},
                                 {R + .14f, eave - .06f},
                                 {R + .04f, eave + .06f},
                                 {R - .3f, eave + .22f},
                                 {.42f, apex - .06f},
                                 {.18f, apex},
                                 {0, apex + .01f}},
                                .1f);
        shop.push_back(turned("Conical roof", coat, roof, cone, 330, [&](Vec3 p, float a) {
            float r = std::hypot(p.x, p.y), gore = kTwoPi / 18;
            float seam = std::max(crease(a, gore, .03f / std::max(.4f, r)), crease(r, .5f * R, .035f));
            Vec4 c = paint(lerp(white, blue, .22f), p, a * 5, r, 0, seam);
            // Dust settles on the lee of each plate and birds favour the peak.
            float soil = wear * smoothstep(.05f, .5f, fbm(phase + p * Vec3{1.1f, 1.1f, 1}, 4));
            Vec3 k = lerp(c.xyz(), {.27f, .255f, .215f}, .38f * soil);
            p.z += .007f * seam + .01f * gradient_noise(phase + p * .8f);
            return Skin{p, {k, luminance(k)}};
        }));
        auto a = group("Compression ring", frost, tank);
        a.turn({{R, spring - .3f}, {R + .05f, spring - .28f}, {R + .05f, spring + .02f}, {R, spring + .04f}}, 200);
        a.to(0, 0, 0).turn({{riser + .02f, bowl - .5f}, {riser + .34f, bowl + .03f}, {riser + .06f, bowl + .16f}}, 48,
                           true);
    }

    void columns() {
        for (int i = 0; i < legs; ++i) {
            float l = length(leg(i, balcony + .7f) - leg(i, pier));
            Mat4 f = along(i, pier);
            shop.push_back(sheet("Tubular leg", frost, column, 26, int(l / .13f), true, [&](float u, float v) {
                float a = kTwoPi * u, h = l * v, seam = crease(h, 5.2f, .05f);
                Vec3 o = radial(a, tube + .007f * seam);
                Vec3 p = f.transform_point({o.x, o.y, h});
                Vec4 c = paint(white, p, a * tube + 9 * i, h, 0, seam);
                float splash = wear * smoothstep(1.5f, .1f, h + .5f * gradient_noise(phase + p * 2));
                Vec3 k = lerp(c.xyz(), {.17f, .12f, .078f}, .5f * splash);
                return Skin{p, {k, lerpf(c.w, .2f, .5f * splash)}, .2f * splash};
            }));
            auto a = group("Leg fittings", frost, column).in(f);
            a.drum(tube * 1.9f, tube * 1.9f, -.03f, .012f, 28);
            for (int k = 0; k < 8; ++k) {
                Vec3 d = radial(kTwoPi * k / 8);
                a.bar(d * tube + Z * .15f, d * (tube * 1.8f) + Z * .15f, .016f, .28f);
                bolt(f.transform_point(radial(kTwoPi * (k + .5f) / 8, tube * 1.62f, .012f)), f.transform_vector(Z),
                     .021f, column, wear > .45f && k % 3 == 1);
            }
            a.in(at({0, 0, l - .02f})).turn({{tube, 0}, {tube * .7f, .12f}, {0, .17f}}, 26, true);
            // Saddle plate spreads the column reaction into the shell.
            auto w = group("Saddles", frost, column).in(Mat4::rotation_z(kTwoPi * (i + .5f) / legs));
            float half = .62f / R;
            w.turn({{R + .004f, spring - .1f},
                    {R + .022f, spring - .1f},
                    {R + .022f, spring + 1.25f},
                    {R + .004f, spring + 1.25f}},
                   12, false, -half, half);
        }
    }

    void bracing() {
        auto a = group("Struts", frost, brace), r = group("Tension rods", frost, brace);
        for (int i = 0; i < legs; ++i) {
            int n = (i + 1) % legs;
            for (int k = 1; k < 3; ++k) {
                Vec3 p = leg(i, tier[k]), q = leg(n, tier[k]), u = normalize(q - p);
                a.rod(p + u * tube, q - u * tube, .125f, 18);
                for (float s : {tube + .16f, length(q - p) - tube - .16f})
                    a.in(facing(p + u * s, u)).drum(.17f, .17f, -.014f, .014f, 18);
                r.rod(leg(i, tier[k]), Vec3{0, 0, tier[k]} + radial(kTwoPi * (i + .5f) / legs, riser), .016f, 8);
            }
            for (int k = 0; k < 3; ++k) {
                float lo = tier[k] + (k ? .12f : .35f), hi = tier[k + 1] - .12f;
                Vec3 e[2][2] = {{leg(i, lo), leg(n, hi)}, {leg(n, lo), leg(i, hi)}};
                Vec3 out_ = normalize(e[0][0] + e[1][0]);
                for (int j = 0; j < 2; ++j) {
                    Vec3 p = e[j][0], q = e[j][1], u = normalize(q - p), o = out_ * (j ? .035f : -.035f);
                    p += u * (tube * .9f) + o;
                    q += u * (-tube * .9f) + o;
                    // Slack rods sag slightly between the turnbuckle and the clevis.
                    Vec3 m = lerp(p, q, .5f) - Z * (.012f + .05f * env.wind_damage);
                    r.pipe({p, lerp(p, m, .5f) - Z * .006f, m, lerp(m, q, .5f) - Z * .006f, q}, .021f, 0, 8);
                    Vec3 t = lerp(p, q, .27f);
                    for (float s : sides) {
                        Vec3 w = normalize(cross(u, out_)) * (.034f * s);
                        r.bar(t - u * .24f + w, t + u * .24f + w, .02f, .022f, out_);
                        r.in(facing(t + u * (.24f * s), u)).drum(.036f, .036f, -.04f, .04f, 6);
                    }
                    for (int s = 0; s < 2; ++s) {
                        Vec3 g = s ? q : p, d = s ? -u : u;
                        r.bar(g - d * .1f, g + d * .28f, .016f, .16f, normalize(cross(u, out_)));
                        r.in(facing(g + d * .2f, out_)).drum(.032f, .032f, -.05f, .05f, 12);
                    }
                }
            }
        }
    }

    void standpipe() {
        shop.push_back(turned("Riser jacket", alloy, stem,
                              dense<Vec2>({{riser, pier - .1f}, {riser, bowl - .3f}}, .09f), 64, [&](Vec3 p, float a) {
                                  // Lapped aluminium lagging, banded every course and dented near the ground.
                                  float h = p.z - pier, lap = crease(h, .92f, .03f),
                                        course = value_noise({std::floor(h / .92f), 5, phase.x});
                                  float dent =
                                      smoothstep(.3f, .6f, gradient_noise(phase + p * 1.6f)) * smoothstep(3, 1, h);
                                  float run =
                                      smoothstep(.1f, .7f, gradient_noise({a * 9, h * .3f, phase.y}) + .3f * lap);
                                  Vec3 c = Vec3{.47f, .475f, .47f} * (.82f + .24f * course - .2f * lap);
                                  c = lerp(c, {.2f, .185f, .15f}, .5f * wear * run);
                                  p += radial(a) * (.01f * lap - .035f * dent);
                                  return Skin{p, {c, luminance(c) * .9f}};
                              }));
        auto a = group("Riser base", frost, stem);
        a.turn({{riser * 1.5f, pier - .02f},
                {riser * 1.5f, pier + .03f},
                {riser * 1.04f, pier + .05f},
                {riser * 1.04f, pier + .5f}},
               48);
        for (int i = 0; i < 16; ++i)
            bolt(radial(kTwoPi * i / 16, riser * 1.3f, pier + .035f), Z, .017f, stem, i % 5 == 0);
        auto hatch = a.in(facing(radial(1.2f, riser, pier + 1.35f), radial(1.2f)));
        hatch.drum(.36f, .36f, -.1f, .09f, 32);
        hatch.drum(.43f, .43f, .09f, .125f, 32);
        for (int i = 0; i < 12; ++i)
            bolt(hatch.frame.transform_point(radial(kTwoPi * i / 12, .395f, .125f)), hatch.frame.transform_vector(Z),
                 .011f, stem, false);
    }

    void gallery() {
        float in = R + .02f, ro = R + 1.02f, slot = kTwoPi * .5f / legs;
        shop.push_back(turned("Balcony plate", frost, walk,
                              dense<Vec2>({{ro, balcony - .012f},
                                           {ro, balcony},
                                           {in, balcony},
                                           {in, balcony - .012f},
                                           {ro - .01f, balcony - .013f}},
                                          .12f),
                              420, [&](Vec3 p, float a) {
                                  float r = std::hypot(p.x, p.y),
                                        puddle = wear * smoothstep(.1f, .55f, fbm(phase + p * 1.5f, 4));
                                  Vec4 c = paint(white * .9f, p, a * R, r, 0, crease(a * R, 2.4f, .04f));
                                  Vec3 k = lerp(c.xyz(), {.21f, .15f, .1f}, .6f * puddle);
                                  // Trapdoor over the leg ladder.
                                  bool gap = std::abs(std::remainder(a - slot, kTwoPi)) * R < .42f && r > R + .3f;
                                  return Skin{p, {k, luminance(k)}, 0, 0, !gap};
                              }));
        auto a = group("Balcony girder", frost, walk);
        a.turn({{ro - .02f, balcony - .26f},
                {ro + .04f, balcony - .26f},
                {ro + .04f, balcony - .25f},
                {ro, balcony - .25f},
                {ro, balcony - .012f}},
               240);
        for (int i = 0; i < legs * 5; ++i) {
            Vec3 d = radial(kTwoPi * i / (legs * 5));
            a.bar(d * in + Z * (balcony - .1f), d * ro + Z * (balcony - .1f), .01f, .17f);
        }
        Path ring;
        for (int i = 0; i <= 120; ++i) ring.push_back(radial(kTwoPi * i / 120, ro - .03f, balcony));
        auto g = group("Balcony railing", frost, rail);
        g.guard(ring, 1.45f, .1f, 1.08f, .023f);
        int bars = int(kTwoPi * ro / .29f);
        for (int i = 0; i < bars; ++i)
            g.rod(radial(kTwoPi * i / bars, ro - .03f, balcony + .1f),
                  radial(kTwoPi * i / bars, ro - .03f, balcony + 1.07f), .008f, 5);
    }

    void access() {
        float l = length(leg(0, balcony) - leg(0, pier)), off = tube + .19f;
        auto a = group("Leg ladder", zinc, climb).in(along(0, pier) * at({0, off, 0}));
        a.ladder(2.1f, l + 1.05f, 4.4f);
        for (float h = 2.4f; h < l; h += 2.4f)
            for (float s : sides) a.bar({.23f * s, 0, h}, {.17f * s, -.27f, h}, .008f, .05f);
        a.of(panel).box({0, .03f, 2.9f}, {.46f, .012f, 1.3f});
        a.rod({.3f, .02f, 2.3f}, {.3f, .02f, l + 1}, .006f, 5);
        // Shell ladder, then hoops laid up the roof slope to the hatch.
        float t = kTwoPi * .5f / legs + .55f;
        auto b = group("Shell ladder", zinc, climb)
                     .in(Mat4::from_basis(cross(radial(t), Z), radial(t), Z, radial(t, R + .19f)));
        b.ladder(balcony + .1f, eave + .55f, balcony + 2.4f);
        for (float z = balcony + .6f; z < eave; z += 1.5f)
            for (float s : sides) b.bar({.23f * s, 0, z}, {.23f * s, -.19f, z}, .008f, .05f);
        Vec3 lo = radial(t, R - .2f, slope(R - .2f) + .08f), hi = radial(t, 1.2f, slope(1.2f) + .08f),
             u = normalize(hi - lo);
        auto c = group("Roof ladder", zinc, climb)
                     .in(Mat4::from_basis(cross(radial(t), Z), normalize(cross(u, cross(radial(t), Z))), u, lo));
        c.ladder(0, length(hi - lo));
        auto h =
            group("Roof hatch", frost, roof).in(facing(radial(t + .5f, 1.9f, slope(1.9f)), radial(t + .5f, .45f, 1)));
        h.box({0, 0, .06f}, {.78f, .78f, .2f}, .01f);
        h.box({0, 0, .175f}, {.86f, .86f, .035f}, .008f);
        h.of(steel).rod({-.2f, .4f, .21f}, {.2f, .4f, .21f}, .012f);
        h.of(steel).box({0, -.45f, .13f}, {.07f, .05f, .1f}, .004f);
    }

    void peak() {
        auto a = group("Roof vent", frost, lamp).to(0, 0, apex - .03f);
        a.turn({{.3f, 0},
                {.3f, .3f},
                {.27f, .3f},
                {.27f, .42f},
                {.52f, .4f},
                {.54f, .43f},
                {.3f, .58f},
                {.06f, .64f},
                {0, .64f}},
               40, false);
        a.of(black).drum(.265f, .265f, .28f, .43f, 36);
        a.of(zinc).drum(.035f, .03f, .6f, 1.18f, 12);
        a.of(zinc).box({0, 0, 1.18f}, {.5f, .12f, .03f}, .004f);
        for (float s : sides) {
            auto b = a.to(.19f * s, 0, 1.2f);
            b.of(steel).drum(.085f, .085f, 0, .07f, 20);
            b.of(red).turn({{.075f, .07f}, {.082f, .1f}, {.082f, .22f}, {.06f, .29f}, {0, .315f}}, 24, true);
            b.of(steel).drum(.018f, .012f, .31f, .34f, 8);
        }
        // Lightning rod and guard hoop.
        a.of(steel).rod({0, 0, 1.18f}, {0, 0, tall - apex + .03f}, .009f, 6);
        Path ring;
        for (int i = 0; i <= 20; ++i) {
            float t = kTwoPi * i / 20, r = 1.15f;
            ring.push_back(radial(t, r, .03f - .44f * (r - .2f)));
        }
        a.as(rail).guard(ring, 1.1f, 0, .95f, .018f);
    }

    void foundation() {
        for (int i = 0; i < legs; ++i) {
            Vec3 c = leg(i, pier);
            auto a =
                group("Leg pier", concrete, base).in(at({c.x, c.y, 0}) * Mat4::rotation_z(kTwoPi * (i + .5f) / legs));
            a.box({0, 0, .5f * pier - .5f}, {1.5f, 1.5f, pier + 1}, .045f, .12f * std::sin(i * 2.4f));
            a.box({0, 0, pier - .012f}, {1.24f, 1.24f, .05f}, .012f, .25f);
        }
        auto c = group("Riser pier", concrete, base);
        c.drum(1.95f * riser, 1.95f * riser, -1, pier - .03f, 8);
        c.drum(1.6f * riser, 1.6f * riser, pier - .04f, pier + .004f, 40);
        auto v =
            group("Valve vault", concrete, base).in(at({-.36f * spread, .5f * spread, 0}) * Mat4::rotation_z(.12f));
        v.box({0, 0, -.32f}, {2.3f, 1.8f, 1.05f}, .02f);
        for (float s : sides) v.of(alloy).box({.38f * s, 0, .216f}, {.74f, 1.2f, .02f}, .004f);
        for (float s : sides) v.of(steel).box({.38f * s, -.42f, .232f}, {.14f, .04f, .02f}, .004f);
        auto p =
            group("Yard piping", drive, plumbing).in(at({-.36f * spread, .5f * spread, 0}) * Mat4::rotation_z(.12f));
        p.pipe({{1.7f, -.3f, -.6f}, {1.7f, -.3f, .75f}, {1.7f, 1.6f, .75f}, {1.7f, 1.6f, -.6f}}, .11f, .2f, 20);
        p.in(at({1.7f, .65f, .75f}) * Mat4::rotation_z(kHalfPi)).valve(.1f, zinc);
        auto k = group("Telemetry cabinet", panel, base).to(.5f * spread, .42f * spread, 0);
        k.of(concrete).box({0, 0, -.05f}, {1.1f, .8f, .4f}, .015f);
        k.box({0, 0, .88f}, {.8f, .42f, 1.45f}, .012f);
        k.of(zinc).box({0, .02f, 1.63f}, {.92f, .56f, .03f}, .006f);
        k.of(black).box({0, .212f, .9f}, {.008f, .005f, 1.3f});
        k.of(zinc).pipe({{-.55f, 0, .1f}, {-.55f, 0, 3.4f}}, .03f, 0, 10);
        k.of(alloy).pipe({{-.55f, 0, 3.2f}, {-.1f, .5f, 3.3f}}, .012f, 0, 6);
    }

    void overflow() {
        int i = legs / 2;
        Mat4 f = along(i, pier);
        float l = length(leg(i, balcony) - leg(i, pier));
        Vec3 o{tube + .17f, .1f, 0};
        auto p = [&](float h) { return f.transform_point(o + Z * h); };
        Vec3 r = radial(kTwoPi * (i + .5f) / legs), side = f.transform_vector(X);
        auto a = group("Overflow", frost, plumbing);
        Vec3 top = r * (R + .16f) + side * o.x;
        a.pipe({top + Z * (eave - .35f) - r * .3f, top + Z * (eave - .35f), top + Z * (balcony + .5f), p(l - .2f),
                p(.95f), p(.55f) + r * .5f},
               .095f, .3f, 18);
        for (float h = 2; h < l; h += 2.6f)
            a.in(f * at(o + Z * h)).drum(.112f, .112f, -.03f, .03f, 18),
                a.in(f).bar({tube * .8f, .1f, h}, {o.x, .1f, h}, .03f, .05f);
        Vec3 s = p(0) + r * 1.1f;
        auto b = group("Splash block", concrete, plumbing).in(Mat4::from_basis(cross(Z, r), -r, Z, {s.x, s.y, 0}));
        b.box({0, 0, 0}, {.7f, 1.3f, .16f}, .02f);
        for (float e : sides) b.box({.3f * e, 0, .1f}, {.09f, 1.3f, .1f}, .02f);
    }

    void compound() {
        float half = spread + 2.6f, tallness = 2.1f, bay = 2 * half / std::round(2 * half / 2.7f);
        uint32_t mesh;
        {
            Prototype p;
            p.name = "Chain-link bay";
            auto& w = p.curves.emplace_back();
            w.part = fence;
            w.material = zinc;
            float pitch = .078f;
            for (int d : {-1, 1})
                for (float c = -tallness; c < bay; c += pitch) {
                    float x0 = std::max(0.f, c), x1 = std::min(bay, c + tallness);
                    if (x1 - x0 < .02f) continue;
                    auto z = [&](float x) { return d > 0 ? x - c : tallness - (x - c); };
                    w.add_strand({{x0, .003f * d, z(x0) + .05f}, {x1, .003f * d, z(x1) + .05f}}, {.0021f, .0021f});
                }
            for (int k = 0; k < 3; ++k) {
                float y = .1f + .11f * k, z = tallness + .15f + .11f * k;
                w.add_strand({{0, y, z}, {.5f * bay, y, z - .02f}, {bay, y, z}}, {.0024f, .0024f, .0024f});
                for (float x = .06f; x < bay; x += .125f)
                    for (int s : {-1, 1})
                        w.add_strand({{x, y - .012f, z - .012f * s}, {x + .012f, y + .012f, z + .012f * s}},
                                     {.0014f, .0006f});
            }
            Rig a{p.meshes.emplace_back(), zinc, fence};
            a.drum(.03f, .03f, -.6f, tallness + .07f, 12);
            a.rod({0, 0, tallness + .06f}, {0, .36f, tallness + .42f}, .011f, 6);
            a.rod({0, 0, tallness + .05f}, {bay, 0, tallness + .05f}, .021f, 10);
            a.rod({0, 0, .07f}, {bay, 0, .07f}, .004f, 5);
            mesh = out.add_prototype(std::move(p));
        }
        int n = int(std::round(2 * half / bay));
        for (int e = 0; e < 4; ++e)
            for (int i = 0; i < n; ++i) {
                if (e == 0 && (i == 1 || i == 2)) continue; // Double-leaf gate opening.
                Mat4 xf = Mat4::rotation_z(kHalfPi * e) * at({half - bay * i, half, 0}) * Mat4::rotation_z(kPi) *
                          Mat4::scale({1, -1, 1});
                place(mesh, xf * Mat4::rotation_x(.015f * std::sin(i * 2.7f + e)));
            }
        auto g = group("Gate", zinc, fence);
        for (int i = 1; i <= 3; i += 2) g.to(half - bay * i, half, 0).drum(.055f, .055f, -.6f, tallness + .2f, 16);
        for (int leaf : {0, 1}) {
            float x = half - bay * (leaf ? 3 : 1), s = leaf ? 1.f : -1.f, l = bay - .09f;
            float swing = leaf ? .04f : .1f;
            auto d = g.in(at({x + .07f * s, half, 0}) * Mat4::rotation_z(leaf ? swing : kPi - swing));
            for (float z : {.14f, 1.1f, tallness}) d.rod({0, 0, z}, {l, 0, z}, .02f, 10);
            for (float u : {0.f, l}) d.rod({u, 0, .14f}, {u, 0, tallness}, .02f, 10);
            place(mesh, d.frame * at({0, 0, .06f}) * Mat4::scale({l / bay, 1, .96f}));
            d.of(panel).box({.5f * l, .012f, 1.5f}, {.45f, .004f, .32f});
        }
        auto stone = [=](float x, float y) {
            float d = std::max(std::abs(x), std::abs(y)) - half - .5f;
            float lane = std::max(std::abs(x - half + 2 * bay) - bay * .85f, half - y);
            return smoothstep(.35f, -.35f, std::min(d, lane));
        };
        auto solid = [=, this](float x, float y) {
            float d = std::hypot(x, y) - 1.9f * riser;
            for (int i = 0; i < legs; ++i) {
                Vec3 c = leg(i, pier);
                d = std::min(d, std::hypot(x - c.x, y - c.y) - .74f);
            }
            return d;
        };
        Vec2 field(half + 11);
        grounds(grade, {}, field, .25f, stone, [](float, float) { return false; }, flat);
        gravel(chips, {}, Vec2(half + 1), 17000, .02f,
               [=](float x, float y) { return solid(x, y) < 0 ? 0 : stone(x, y); });
        turf(
            grass, {}, field, 11,
            [=](float x, float y) { return solid(x, y) < 0 ? 0 : std::max(1 - stone(x, y), .02f); }, flat);
        pad({}, {field.x + 1, field.y + 1, 1}, 0, 5, B::MossLichen);
        terrain(70, 60, .47f * tall);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "municipal_elevated_water_tower";
    out.category = "structure.utility";
    Tower t(out, seed, env, params);
    t.vessel();
    t.columns();
    t.bracing();
    t.standpipe();
    t.gallery();
    t.access();
    t.peak();
    t.foundation();
    t.overflow();
    t.compound();
    float reach = t.spread + 1;
    t.close({{-reach, -reach, 0}, {reach, reach, t.tall}}, 92000 * std::pow(t.R / 5.6, 2) + 1400 * t.tall);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("municipal_elevated_water_tower", "structure.utility",
                    "Six-legged municipal steel water tower with ellipsoidal bowl, balcony, rod bracing and wet riser",
                    generate)
