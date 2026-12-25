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
    // Finned induction motor along local X, feet down, drive end at +X.
    void motor(float r, float len, MaterialId dark) const {
        auto a = in(Mat4::rotation_y(kHalfPi));
        a.drum(r * .92f, r * .92f, -len * .5f, len * .36f, 24);
        a.turn({{r * .95f, len * .36f}, {r * .95f, len * .41f}, {r * .5f, len * .47f}, {0, len * .47f}}, 24);
        a.of(dark).turn({{0, -len * .66f}, {r * .7f, -len * .66f}, {r * .96f, -len * .6f}, {r * .96f, -len * .5f}}, 24);
        a.of(dark).drum(r * .16f, r * .16f, len * .45f, len * .66f, 10);
        for (int i = 0; i < 28; ++i) {
            Vec3 d = radial(kTwoPi * i / 28);
            a.in(Mat4::from_basis(d, cross(Z, d), Z, d * r)).box({0, 0, -.08f * len}, {r * .2f, r * .035f, len * .8f});
        }
        box({0, -r * .98f, r * .35f}, {len * .3f, r * .5f, r * .62f}, .008f);
        for (float s : sides) box({s * len * .27f, 0, -r * 1.04f}, {len * .15f, r * 1.7f, r * .22f}, .004f);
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
    MaterialId stainless = finish("pickled_stainless", {.41f, .4f, .38f}, .43f, .33f, .93f);
    MaterialId steel = finish("mill_steel", {.105f, .103f, .1f}, .14f, .5f, .62f);
    MaterialId yellow = finish("safety_yellow", {.66f, .36f, .022f}, .56f, .46f, 0, .2f);
    MaterialId orange = finish("rescue_orange", {.6f, .11f, .015f}, .58f, .5f, 0, .1f);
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
    // Reflectance of a cast wall: s metres along it, drop metres below its top edge.
    // Panel joints and form ties trap grime. Runoff leaves streaks that thin out downward.
    Vec4 cast(Vec3 p, float s, float drop) const {
        Vec3 q = phase + p;
        float cloud = fbm(q * .7f, 4), fine = fbm(q * 5, 3),
              pour = value_noise({std::floor(s / 2.44f), 3.7f, phase.x}) - .5f;
        float seam = std::max(crease(s, 2.44f, .032f), crease(drop + .02f, 1.22f, .026f));
        float tie =
            smoothstep(.05f, .02f, std::hypot(std::remainder(s + .61f, 1.22f), std::remainder(drop - .4f, .61f)));
        float run =
            gradient_noise({s * 5.3f, drop * .32f, phase.y}) + .5f * gradient_noise({s * 17, drop * .7f, phase.z});
        float streak = wear * smoothstep(-.05f, .55f, run) * std::exp(-.75f * std::max(0.f, drop));
        float lime = wear * smoothstep(.36f, .7f, gradient_noise({s * 3.1f, drop * .5f, phase.z + 9}));
        float tone = 1 + .22f * cloud + .15f * fine + .14f * pour - .3f * seam - .34f * tie;
        Vec3 c = lerp(Vec3{.262f, .246f, .212f}, {.215f, .196f, .16f}, .7f * wear) * tone;
        c = lerp(c, {.082f, .077f, .06f}, saturate(.72f * streak));
        c = lerp(c, {.4f, .385f, .345f}, .35f * lime * (1 - streak));
        return {c, luminance(c) * 1.12f + .01f};
    }
    // Reflectance of a trafficked horizontal pour.
    Vec4 slab(Vec3 p) const {
        Vec3 q = phase + p;
        float cloud = fbm(q * .55f, 4), fine = fbm(q * 4.2f, 3),
              blot = smoothstep(.12f, .5f, fbm(q * 1.3f + Vec3(7), 3));
        Vec3 c = lerp(Vec3{.275f, .26f, .226f}, {.226f, .208f, .172f}, .75f * wear) * (1 + .24f * cloud + .16f * fine);
        c = lerp(c, {.105f, .097f, .078f}, wear * .55f * blot);
        return {c, luminance(c) * 1.12f + .01f};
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
    CutoutVolume& dig(Vec3 centre, Vec3 half, float level, float blend, B mat) {
        auto& c = pad(centre, half, level, blend, mat);
        c.kind = Kind::ChannelTrough;
        return c;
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

// Mesophilic digester: a post-tensioned precast tank under a double-membrane gas
// holder, with its heating plant alongside and a waste-gas burner kept well clear.
struct Digester : Site {
    using Site::Site;
    float R = .5f * clampf(params.get_float("diameter", 14), 8, 30),
          H = clampf(params.get_float("wall_height", 9), 4, 16);
    float rise = clampf(params.get_float("dome_rise", .235f * 2 * R), 1.2f, R), seat = R - .52f;
    float foot = deg_to_rad(38), pitch = .272f / (R + .62f); // Stair start and radians per tread.
    int treads = int(std::ceil(H / .187f));
    float head = foot + pitch * treads + .2f, gas = deg_to_rad(163), flareAt = R + 5.6f;
    float bx0 = R - .55f, bx1 = R + 6.2f, by = 2.7f, bh = 3.55f;
    PartId wall = out.register_part("Precast wall panels", "digester.wall");
    PartId ring = out.register_part("Ring beam", "digester.beam");
    PartId dome = out.register_part("Gas-holder membrane", "digester.roof");
    PartId crown = out.register_part("Crown fittings", "digester.gas_fitting");
    PartId stairs = out.register_part("Spiral stair", "digester.stair");
    PartId rail = out.register_part("Handrail", "infrastructure.barrier");
    PartId house = out.register_part("Control building masonry", "building.wall");
    PartId cover = out.register_part("Control building roof", "building.roof");
    PartId door = out.register_part("Doors and louvres", "building.door");
    PartId plant = out.register_part("Roof plant", "building.ventilation");
    PartId biogas = out.register_part("Insulated biogas main", "digester.gas_pipe");
    PartId sludge = out.register_part("Sludge pipework", "digester.pipe");
    PartId flare = out.register_part("Waste-gas burner", "digester.flare");
    PartId base = out.register_part("Slabs and plinths", "ground.pavement");
    PartId grade = out.register_part("Grounds", "ground.lawn");
    PartId chips = out.register_part("Stone apron", "ground.gravel");
    PartId grass = out.register_part("Mown grass", "vegetation.grass");
    MaterialId fabric = membrane();
    MaterialId brick = masonry();
    MaterialId felt = earthen("roof_felt", B::AsphaltWeathered, D::MembraneRoof, {.2f, .195f, .18f}, .23f, .1f, 20);
    MaterialId green = finish("door_green", {.035f, .085f, .06f}, .16f, .42f, 0, .25f);

    MaterialId membrane() {
        auto m = out.custom_materials.get(finish("pvc_membrane", {.5f, .515f, .485f}, .55f, .44f, 0, .12f));
        m.micro_detail = D::None;
        m.bump_strength = 0;
        return out.custom_materials.set_material(m);
    }
    MaterialId masonry() {
        auto m = out.custom_materials.get(mat_id(B::WeatheredRedBrick));
        m.name = "facing_brick";
        m.micro_detail = D::RunningBondBrick;
        m.reflectance = Spectrum12::from_rgb_and_nir({.215f, .115f, .073f}, .27f);
        m.weathering_tint = {.11f, .08f, .056f};
        return out.custom_materials.register_material(m);
    }

    void tank() {
        constexpr int panels = 24;
        shop.push_back(turned(
            "Precast wall", concrete, wall, dense<Vec2>({{R, -.9f}, {R, H - .5f}}, .075f), 24 * 24,
            [&](Vec3 p, float a) {
                float cell = a / kTwoPi * panels, s = a * R, drop = H - .5f - p.z;
                float gap = std::abs(cell - std::round(cell)) * kTwoPi * R / panels,
                      joint = smoothstep(.075f, .02f, gap);
                Vec3 q = phase + p;
                float tone = value_noise({std::floor(cell), 2.3f, phase.x}) - .5f, cloud = fbm(q * .6f, 4),
                      fine = fbm(q * 5, 3);
                float run = gradient_noise({s * 4.1f, drop * .16f, phase.y}) +
                            .5f * gradient_noise({s * 13, drop * .4f, phase.z});
                float streak = wear * smoothstep(-.1f, .5f, run + .25f * joint) * std::exp(-.3f * drop);
                float leach = wear * smoothstep(.3f, .62f, gradient_noise({s * 2.2f, drop * .3f, phase.z + 5})) * joint;
                // Tendon anchorage pockets are grouted flush but weather paler than the panel.
                float patch = smoothstep(.13f, .1f,
                                         std::max(std::abs(std::abs(cell - std::round(cell)) - .22f) * 1.9f * R / 7,
                                                  std::abs(std::remainder(p.z - .7f, 1.5f))));
                float moss = wear * smoothstep(.9f, .05f, p.z + .5f * gradient_noise(q * 1.8f));
                Vec3 c = lerp(Vec3{.285f, .27f, .235f}, {.225f, .207f, .17f}, .6f * wear) *
                         (1 + .26f * tone + .2f * cloud + .1f * fine);
                c = lerp(c, Vec3{.32f, .31f, .28f} * (1 + .2f * fine), .35f * patch);
                c = lerp(c, {.085f, .08f, .064f}, saturate(.78f * streak));
                c = lerp(c * (1 - .45f * joint), {.41f, .395f, .355f}, .55f * leach);
                c = lerp(c, {.075f, .08f, .043f}, .65f * moss);
                p += radial(a) * (-.024f * joint + .012f * tone);
                return Skin{p, {c, luminance(c) * 1.1f + .06f * moss}, 0, .2f * moss};
            }));
        float lo = H - .52f, ro = R + .15f;
        shop.push_back(turned("Ring beam", concrete, ring,
                              dense<Vec2>({{R - .01f, lo},
                                           {ro - .03f, lo},
                                           {ro, lo + .03f},
                                           {ro, H - .03f},
                                           {ro - .03f, H},
                                           {seat - .3f, H + .012f}},
                                          .06f),
                              520, [&](Vec3 p, float a) {
                                  bool top = p.z > H - .02f;
                                  Skin s{p, top ? slab(p) : cast(p, a * ro, H - p.z)};
                                  float weep = crease(a, kTwoPi / 32, .012f) * wear;
                                  Vec3 c = lerp(s.c.xyz(), {.09f, .086f, .066f},
                                                top ? .4f * wear * smoothstep(seat + .22f, seat, std::hypot(p.x, p.y))
                                                    : .6f * weep);
                                  s.c = {c, luminance(c) * 1.13f};
                                  return s;
                              }));
        auto a = group("Footing", concrete, base);
        a.turn({{R + .42f, -.9f}, {R + .42f, .1f}, {R + .39f, .13f}, {R - .02f, .16f}}, 160);
    }

    // Membrane height above the seat ring at radius r.
    float sag(float r) const { return rise * std::sqrt(std::max(0.f, 1 - std::pow(r / seat, 2.15f))); }

    void holder() {
        constexpr int gores = 28;
        std::vector<Vec2> s;
        for (int i = 0; i <= 84; ++i) {
            float t = kHalfPi * i / 84, r = seat * std::cos(t);
            s.push_back({r, H + .12f + sag(r)});
        }
        shop.push_back(turned("Outer membrane", fabric, dome, s, gores * 20, [&](Vec3 p, float a) {
            float r = std::hypot(p.x, p.y), cell = a / kTwoPi * gores, off = std::abs(cell - std::round(cell));
            float low = 1 - r / seat, width = kTwoPi * std::max(r, .3f) / gores;
            float weld = smoothstep(.055f, .03f, off * width) * smoothstep(.5f, .9f, r);
            // Air pressure pillows each gore between its welded seams.
            float pillow = std::sin(kPi * 2 * std::min(off, .5f)) * width * .02f;
            Vec3 q = phase + p, n = normalize(Vec3{p.x, p.y, 1.5f * (p.z - H)});
            float h = p.z - H, wash = gradient_noise({a * seat * 2.2f, low * 2.6f, phase.x}) +
                                      .5f * gradient_noise({a * seat * 7, low * 5, phase.y});
            float grime = wear * (.4f * smoothstep(.0f, .6f, wash) * smoothstep(0, .4f, low + .15f) +
                                  .5f * smoothstep(.5f, 0, h) + .25f * smoothstep(.1f, .5f, fbm(q * .7f, 4)));
            float lichen = wear * smoothstep(.34f, .5f, fbm(q * 2.1f, 4) - .1f * n.y) * smoothstep(1.4f, .2f, h);
            Vec3 c = Vec3{.52f, .535f, .5f} *
                     (1 + .05f * fbm(q * .4f, 3) + .04f * (value_noise({std::floor(cell), 3, 1}) - .5f));
            c = lerp(c * (1 - .13f * weld), {.215f, .215f, .175f}, saturate(.72f * grime));
            c = lerp(c, {.12f, .14f, .07f}, .55f * lichen);
            p += n * (pillow + .008f * weld + .012f * gradient_noise(q * .9f));
            return Skin{p, {c, luminance(c) * 1.06f}};
        }));
        auto a = group("Clamp ring", zinc, dome);
        a.turn({{seat + .14f, H + .01f}, {seat + .14f, H + .1f}, {seat + .02f, H + .12f}, {seat - .06f, H + .2f}}, 200);
        for (int i = 0; i < 150; ++i)
            bolt(radial(kTwoPi * i / 150, seat + .08f, H + .108f), Z, .011f, dome, wear > .4f && i % 7 == 2);

        // Crown plate: relief valve with flame arrester, sight glass and level gauge.
        float z = H + .12f + rise;
        auto c = group("Crown plate", zinc, crown).to(0, 0, z);
        c.turn({{1.02f, -.09f}, {1.02f, .03f}, {.95f, .05f}, {0, .05f}}, 56);
        for (int i = 0; i < 20; ++i) bolt(radial(kTwoPi * i / 20, .97f, z + .045f), Z, .014f, crown, false);
        auto v = c.of(yellow).to(.34f, -.3f, .05f);
        v.turn({{.12f, 0},
                {.12f, .16f},
                {.24f, .18f},
                {.24f, .5f},
                {.13f, .54f},
                {.13f, .62f},
                {.27f, .64f},
                {.25f, .78f},
                {.1f, .88f},
                {0, .88f}},
               32);
        v.to(0, 0, .17f).flange(.17f, .02f);
        c.of(stainless).to(-.42f, .3f, .05f).turn({{.17f, 0}, {.17f, .14f}, {.24f, .14f}, {.24f, .18f}, {0, .2f}}, 28);
        c.of(steel).rod({-.3f, -.45f, .05f}, {-.3f, -.45f, 1.25f}, .022f, 8);
        c.of(panel).box({-.3f, -.45f, .72f}, {.2f, .13f, .28f}, .01f);
    }

    void spiral() {
        float in = R + .16f, wide = .92f, ro = in + wide;
        auto a = group("Stair steelwork", zinc, stairs);
        auto angle = [&](float k) { return foot + pitch * k; };
        auto level = [&](float k) { return H * k / treads; };
        for (int i = 1; i <= treads; ++i) {
            Mat4 f = Mat4::rotation_z(angle(i)) * at({in + .5f * wide, 0, level(i)});
            uint32_t id = item("Grating tread", zinc, stairs, [&](Rig t) {
                for (int k = 0; k < 8; ++k) t.box({0, .125f - .0355f * k, -.014f}, {wide, .005f, .028f});
                for (int k = 0; k < 9; ++k) t.box({(k - 4) * wide * .118f, 0, -.004f}, {.006f, .25f, .006f});
                t.box({0, -.128f, -.012f}, {wide, .02f, .03f});
                for (float s : sides) t.box({s * .5f * wide, 0, -.03f}, {.008f, .25f, .06f});
            });
            place(id, f * at({0, 0, .003f * std::sin(i * 2.1f)}));
            if (i % 6 == 3) {
                // Cantilever bracket off the panel face.
                auto b = a.in(Mat4::rotation_z(angle(i)));
                float z = level(i) - .17f;
                b.bar({R, 0, z}, {ro, 0, z}, .06f, .09f);
                b.bar({R, 0, z - .75f}, {ro - .12f, 0, z - .04f}, .05f, .05f);
                b.box({R + .008f, 0, z - .36f}, {.016f, .16f, 1.05f}, .002f);
                for (float h : {.05f, -.8f})
                    bolt(radial(angle(i), R + .016f, z + h), radial(angle(i)), .013f, stairs, wear > .5f);
            }
        }
        for (float r : {in, ro}) {
            Path top, mid;
            for (int i = 0; i <= treads; ++i) {
                Vec3 p = radial(angle(i), r, level(i));
                if (i) a.bar(radial(angle(i - 1), r, level(i - 1) - .07f), p - Z * .07f, .01f, .24f);
                if (r < ro) continue;
                top.push_back(p + Z);
                mid.push_back(p + Z * .53f);
                if (i % 4 == 0 || i == treads) a.as(rail).rod(p - Z * .1f, p + Z, .02f, 8);
            }
            if (r < ro) continue;
            a.as(rail).pipe(top, .021f, 0, 10);
            a.as(rail).pipe(mid, .017f, 0, 8);
        }
        // Head landing, then a guard right round the ring beam.
        float t0 = angle(treads), t1 = t0 + 1.35f / ro;
        a.turn({{ro, H - .2f}, {ro, H - .001f}, {in - .1f, H - .001f}, {in - .1f, H - .2f}}, 10, false, t0, t1);
        for (float t : {t0 + .03f, t1 - .03f}) {
            a.bar(radial(t, R, H - 1.1f), radial(t, ro - .05f, H - .22f), .06f, .06f);
            a.bar(radial(t, R, H - .24f), radial(t, ro, H - .24f), .06f, .1f);
        }
        a.as(rail).guard({radial(t0, ro - .02f, H), radial(.5f * (t0 + t1), ro - .02f, H), radial(t1, ro - .02f, H),
                          radial(t1, R + .1f, H)},
                         1.2f);
        Path loop;
        for (int i = 0; i <= 110; ++i)
            loop.push_back(radial(lerpf(t1, t0 + kTwoPi - .02f, i / 110.f), R + .1f, H + .01f));
        a.as(rail).guard(loop, 1.7f, .1f, 1.07f);
        a.of(concrete)
            .as(base)
            .in(Mat4::rotation_z(foot - .02f))
            .box({in + .5f * wide, -.35f, -.05f}, {1.3f, 1.1f, .36f}, .02f);
    }

    struct Opening {
        float x0, x1, z0, z1;
    };
    // Masonry leaf along local X with its outer face at local Y = 0, facing -Y.
    void leaf(Rig a, float x0, float x1, float z0, float z1, float t, const std::vector<Opening>& holes) const {
        std::vector<float> cuts{x0, x1};
        for (auto& o : holes) cuts.push_back(o.x0), cuts.push_back(o.x1);
        std::sort(cuts.begin(), cuts.end());
        for (size_t i = 1; i < cuts.size(); ++i) {
            float l = cuts[i - 1], r = cuts[i], z = z0;
            if (r - l < .001f) continue;
            auto put = [&](float lo, float hi) {
                if (hi > lo) a.box({.5f * (l + r), .5f * t, .5f * (lo + hi)}, {r - l, t, hi - lo});
            };
            for (auto& o : holes)
                if (o.x0 <= l && o.x1 >= r) put(z, o.z0), z = o.z1;
            put(z, z1);
        }
    }

    void building() {
        auto a = group("Control building", brick, house);
        float t = .3f, mid = .5f * (bx0 + bx1), len = bx1 - bx0, top = bh + .42f;
        auto face = [&](int side) {
            // 0 faces +Y, 1 faces -Y, 2 faces +X.
            if (side == 2) return a.in(at({bx1, 0, 0}) * Mat4::rotation_z(kHalfPi));
            return side ? a.in(at({mid, -by, 0})) : a.in(at({mid, by, 0}) * Mat4::rotation_z(kPi));
        };
        std::vector<Opening> front{{-.5f * len + .75f, -.5f * len + 2.55f, .1f, 2.35f}, {.35f, 1.55f, 1.15f, 2.25f}};
        std::vector<Opening> back{{-1.6f, -.4f, 1.15f, 2.25f}, {.5f, 1.7f, 1.15f, 2.25f}},
            end{{-1.1f, 1.1f, 1.7f, 2.6f}};
        leaf(face(0), -.5f * len, .5f * len, -.8f, top, t, front);
        leaf(face(1), -.5f * len, .5f * len, -.8f, top, t, back);
        leaf(face(2), -by + t, by - t, -.8f, top, t, end);
        auto trim_ = [&](int side, const Opening& o, bool sill) {
            auto f = face(side).of(concrete);
            f.box({.5f * (o.x0 + o.x1), .06f, o.z1 + .1f}, {o.x1 - o.x0 + .4f, .16f, .2f}, .008f);
            if (sill) f.box({.5f * (o.x0 + o.x1), .04f, o.z0 - .035f}, {o.x1 - o.x0 + .16f, .22f, .07f}, .008f);
        };
        // Louvred plant-room openings, with dark ductwork behind the blades.
        auto louvre = [&](int side, const Opening& o) {
            auto f = face(side).of(alloy).as(door);
            float w = o.x1 - o.x0, h = o.z1 - o.z0, x = .5f * (o.x0 + o.x1);
            f.of(mat_id(B::DarkInterior)).box({x, .24f, .5f * (o.z0 + o.z1)}, {w, .02f, h});
            for (float s : sides) {
                f.box({x + s * (.5f * w - .02f), .1f, .5f * (o.z0 + o.z1)}, {.04f, .09f, h});
                f.box({x, .1f, (s > 0 ? o.z1 - .02f : o.z0 + .02f)}, {w, .09f, .04f});
            }
            for (float z = o.z0 + .09f; z < o.z1 - .05f; z += .075f)
                f.in(at({x, .1f, z}) * Mat4::rotation_x(-.7f)).box({}, {w - .06f, .085f, .004f});
        };
        trim_(0, front[0], false);
        trim_(0, front[1], true);
        louvre(0, front[1]);
        for (auto& o : back) trim_(1, o, true), louvre(1, o);
        trim_(2, end[0], true);
        louvre(2, end[0]);
        auto f = face(0).of(green).as(door);
        for (float s : sides) {
            float x = .5f * (front[0].x0 + front[0].x1) + s * .455f;
            f.box({x, .15f, 1.21f}, {.86f, .045f, 2.18f}, .004f);
            f.box({x, .125f, 1.72f}, {.52f, .012f, .7f}, .003f);
            f.of(stainless).box({x, .122f, .28f}, {.78f, .006f, .26f});
            f.of(stainless).rod({x - s * .32f, .09f, 1.02f}, {x - s * .32f, .09f, 1.28f}, .011f);
            f.of(zinc).box({x + s * .45f, .14f, 1.22f}, {.05f, .1f, 2.25f}, .004f);
        }
        f.of(zinc).box({.5f * (front[0].x0 + front[0].x1), .14f, 2.32f}, {1.8f, .1f, .06f}, .004f);
        f.of(yellow).box({front[0].x1 + .4f, -.012f, 1.75f}, {.3f, .006f, .42f});
        // Lamp over the door, meter box and rainwater pipe.
        f.of(zinc).pipe(
            {{-.5f * len + 1.65f, 0, 2.85f}, {-.5f * len + 1.65f, -.28f, 2.95f}, {-.5f * len + 1.65f, -.36f, 2.82f}},
            .016f, .1f, 8);
        f.of(black)
            .in(at({-.5f * len + 1.65f, -.36f, 2.66f}))
            .turn({{.19f, 0}, {.17f, .04f}, {.06f, .13f}, {.03f, .18f}}, 24);
        f.of(panel).box({2.1f, -.09f, 1.45f}, {.42f, .18f, .62f}, .012f);
        f.of(zinc).pipe({{2.1f, -.06f, 1.14f}, {2.1f, -.06f, .02f}}, .022f, 0, 8);
        for (int s : {0, 1}) {
            float x = s ? -.5f * len + .2f + .55f : .5f * len - .3f;
            auto d = face(s).of(alloy).as(plant);
            d.box({x, -.09f, top - .52f}, {.28f, .18f, .22f}, .01f);
            d.pipe({{x, -.09f, top - .6f}, {x, -.09f, .22f}, {x, -.24f, .1f}}, .045f, .1f, 12);
            for (float z : {.8f, 1.9f, 2.9f}) d.box({x, -.055f, z}, {.14f, .1f, .03f});
        }

        auto r = group("Flat roof", felt, cover);
        shop.push_back(sheet("Felt roof", felt, cover, 60, 48, false, [&](float u, float v) {
            Vec3 p{lerpf(bx0, bx1 - t, u), lerpf(-by + t, by - t, v), bh};
            Vec3 q = phase + p;
            float puddle = wear * smoothstep(.12f, .4f, fbm(q * .7f, 4)), lap = crease(p.y, 1, .035f),
                  edge = smoothstep(.45f, 0, by - t - std::abs(p.y));
            Vec3 c = Vec3{.21f, .205f, .19f} * (1 + .2f * fbm(q * 3, 3) - .22f * lap);
            c = lerp(c, {.078f, .076f, .058f}, saturate(.65f * puddle + .4f * edge * wear));
            p.z += .02f * fbm(q * .5f, 2) + .006f * lap;
            return Skin{p, {c, luminance(c) * 1.15f}, 0, .3f * puddle};
        }));
        auto cope = r.of(concrete);
        for (float s : sides)
            cope.box({mid + .1f, s * (by - .5f * t), top + .035f}, {len + .12f, t + .1f, .08f}, .012f, .1f * s);
        cope.box({bx1 - .5f * t, 0, top + .035f}, {t + .1f, 2 * by - 2 * t - .1f, .08f}, .012f);
        auto h = group("Roof plant", panel, plant).to(bx1 - 2, -.9f, bh + .02f);
        h.of(steel).box({0, 0, .09f}, {1.5f, 1.1f, .16f}, .004f);
        h.box({0, 0, .62f}, {1.4f, 1, .92f}, .02f);
        for (int i = 0; i < 20; ++i)
            for (float s : sides) h.of(black).box({-.62f + .065f * i, .503f * s, .6f}, {.03f, .006f, .72f});
        h.to(0, 0, 1.085f).of(black).drum(.4f, .4f, 0, .012f, 36);
        for (float q = .1f; q < .43f; q += .055f) h.of(zinc).to(0, 0, 1.13f).hoop(q, .004f, 36, 4);
        for (int i = 0; i < 5; ++i)
            h.of(steel).in(Mat4::rotation_z(kTwoPi * i / 5)).box({.19f, 0, 1.11f}, {.34f, .11f, .008f});
        auto k = group("Boiler flue", stainless, plant).to(bx0 + 2.2f, .9f, bh);
        k.turn({{.3f, 0}, {.17f, .22f}}, 28);
        k.drum(.15f, .15f, 0, 2.7f, 28);
        k.turn({{.15f, 2.6f}, {.19f, 2.6f}, {.19f, 2.68f}, {.15f, 2.7f}}, 28);
        k.turn({{0, 2.86f}, {.28f, 2.84f}, {.02f, 3}}, 28);
        for (int i = 0; i < 3; ++i)
            k.of(steel).rod(radial(2.1f * i, .15f, 2.68f), radial(2.1f * i, .2f, 2.86f), .006f, 5);
        auto s = group("Roof hatch", alloy, cover).to(bx1 - 1.9f, 1.25f, bh);
        s.box({0, 0, .14f}, {.95f, .95f, .3f}, .01f);
        s.box({0, 0, .31f}, {1.04f, 1.04f, .05f}, .012f);
        auto slab_ = group("Door slab", concrete, base);
        slab_.box({bx0 + 5.05f, by + .7f, -.06f}, {2.6f, 1.4f, .32f}, .02f);
    }

    void gasLine() {
        // Lagged main: down the membrane on sliding shoes, over the beam, then along a pipe track.
        Vec3 d = radial(gas), side = cross(Z, d);
        float z = H + .12f, r = .105f;
        auto a = group("Biogas main", alloy, biogas);
        Path p{Z * (z + rise + .05f) + d * .55f, Z * (z + rise + .55f) + d * .55f, Z * (z + rise + .55f) + d * 1.25f};
        for (float s = 1.7f; s < seat - .3f; s += .45f) p.push_back(d * s + Z * (z + sag(s) + .3f + .035f * s));
        float drop = R + .48f, track = .82f;
        p.insert(p.end(), {d * (seat + .1f) + Z * (H + .95f), d * drop + Z * (H + .8f), d * drop + Z * track,
                           d * (flareAt - .55f) + Z * track});
        auto run = fillet(p, .32f);
        a.pipe(run, r, 0, 20);
        float walked = 0;
        for (size_t i = 1; i < run.size(); ++i) {
            float l = length(run[i] - run[i - 1]);
            for (float s = std::ceil(walked / .9f) * .9f; s < walked + l; s += .9f) {
                Vec3 u = (run[i] - run[i - 1]) / l;
                a.of(stainless)
                    .in(facing(run[i - 1] + u * (s - walked), u))
                    .drum(r + .006f, r + .006f, -.012f, .012f, 20);
            }
            walked += l;
        }
        for (float h = 1.8f; h < H; h += 1.9f) {
            auto b = a.of(zinc).in(Mat4::from_basis(d, side, Z, Z * h));
            b.bar({R, 0, 0}, {drop + .14f, 0, 0}, .06f, .06f);
            b.box({R + .008f, 0, 0}, {.016f, .2f, .22f}, .002f);
            b.to(drop, 0, .035f).hoop(r + .012f, .012f, 24, 6);
        }
        for (float s = R + 1.3f; s < flareAt; s += 1.75f) {
            Vec3 q = d * s;
            a.of(zinc).box(q + Z * (.5f * (track - r)), {.08f, .08f, track - r});
            a.of(zinc).in(Mat4::from_basis(d, side, Z, q + Z * (track - r - .02f))).box({}, {.1f, .36f, .04f});
            a.of(concrete).as(base).in(Mat4::from_basis(d, side, Z, q)).box({0, 0, -.12f}, {.42f, .42f, .42f}, .02f);
        }
        // Condensate trap, isolating valve and flame arrester in the horizontal run.
        Mat4 f = Mat4::from_basis(d, side, Z, d * (R + 1.75f) + Z * track);
        auto v = group("Gas train", yellow, biogas).in(f);
        v.valve(.1f, zinc);
        auto t = v.to(1.15f, 0, 0);
        t.turn({{0, -.52f}, {.16f, -.5f}, {.21f, -.42f}, {.21f, .16f}, {.14f, .24f}, {0, .26f}}, 32, true);
        t.of(zinc).pipe({{0, 0, -.5f}, {0, 0, -.62f}, {0, .3f, -.62f}}, .02f, .05f, 8);
        auto x = v.to(2.15f, 0, 0).in(Mat4::rotation_y(kHalfPi));
        x.turn({{.11f, -.3f}, {.23f, -.16f}, {.23f, .16f}, {.11f, .3f}}, 32);
        for (float s : sides) x.to(0, 0, .3f * s).flange(.1f, .018f);
    }

    void burner() {
        Vec3 d = radial(gas), c = d * flareAt;
        Mat4 f = Mat4::from_basis(d, cross(Z, d), Z, c);
        auto a = group("Flare stack", stainless, flare).in(f);
        a.of(concrete).as(base).box({0, 0, -.1f}, {1.9f, 1.9f, .5f}, .025f);
        float h = 5.6f;
        a.drum(.26f, .26f, .15f, .175f, 28);
        for (int i = 0; i < 6; ++i) {
            Vec3 q = radial(kTwoPi * i / 6);
            a.bar(q * .1f + Z * .29f, q * .24f + Z * .29f, .01f, .22f);
            bolt(f.transform_point(radial(kTwoPi * (i + .5f) / 6, .21f, .175f)), Z, .013f, flare, false);
        }
        a.pipe({{-.62f, 0, .82f}, {0, 0, .82f}}, .085f, 0, 20);
        for (float z : {2.2f, 4.f}) a.to(0, 0, z).flange(.115f, .018f);
        // Heat has straw-tinted and blued the shroud toward its lip.
        shop.push_back(turned(
            "Burner shroud", stainless, flare,
            dense<Vec2>(
                {{.115f, .16f}, {.115f, h - .15f}, {.38f, h}, {.38f, h + 1.25f}, {.365f, h + 1.25f}, {.365f, h}}, .05f),
            44, [&](Vec3 p, float t) {
                float heat = smoothstep(h - .2f, h + 1.25f, p.z + .14f * gradient_noise({t * 3, p.z * 3, phase.x})),
                      soot = smoothstep(.8f, 1, heat);
                Vec3 k = lerp(Vec3{.41f, .4f, .38f}, {.36f, .24f, .12f}, smoothstep(.15f, .5f, heat));
                k = lerp(lerp(k, {.12f, .115f, .17f}, smoothstep(.5f, .8f, heat)), {.035f, .03f, .027f}, soot);
                return Skin{f.transform_point(p), {k, luminance(k)}, .3f * heat};
            }));
        for (int i = 0; i < 10; ++i)
            a.of(black).in(Mat4::rotation_z(kTwoPi * i / 10)).box({.383f, 0, h + .2f}, {.008f, .11f, .24f});
        a.of(steel).pipe({{.14f, .05f, .4f}, {.14f, .05f, h - .3f}, {.42f, .05f, h + .1f}, {.42f, .05f, h + 1.05f}},
                         .014f, .12f, 8);
        for (float z = 1; z < h; z += 1.1f) a.of(steel).box({.12f, .05f, z}, {.1f, .06f, .025f});
        auto k = a.of(panel).to(-.1f, .82f, .15f);
        for (float s : sides) k.of(zinc).box({.24f * s, 0, .55f}, {.05f, .05f, 1.1f});
        k.box({0, 0, 1.15f}, {.6f, .22f, .7f}, .012f);
        k.of(black).box({-.12f, .113f, 1.25f}, {.2f, .006f, .13f});
        k.of(orange).in(at({.16f, .11f, 1.25f}) * Mat4::rotation_x(-kHalfPi)).drum(.022f, .02f, 0, .03f, 12);
        k.of(black).pipe({{.2f, 0, .8f}, {.2f, 0, .02f}, {.24f, -.7f, .02f}}, .016f, .08f, 8);
    }

    void pipework() {
        // Draw-off and recirculation lines between the tank and the plant room.
        auto a = group("Sludge lines", drive, sludge);
        for (int i = 0; i < 3; ++i) {
            float y = -by - .55f - .72f * i, z = .55f + .42f * i, x = std::sqrt(R * R - y * y);
            a.pipe({{x - .15f, y, z}, {bx1 - 3.6f + .75f * i, y, z}, {bx1 - 3.6f + .75f * i, -by + .1f, z}}, .11f, .2f,
                   20);
            a.in(at({x + .22f, y, z}) * Mat4::rotation_y(kHalfPi)).flange(.11f);
            a.to(x + 1.05f, y, z).valve(.095f, yellow);
            for (float s : {x + 1.9f, bx1 - 4.2f + .75f * i})
                a.of(zinc).box({s, y, .5f * z - .06f}, {.08f, .08f, z - .1f});
        }
        a.of(concrete).as(base).box({.5f * (R + bx1) - .6f, -by - 1.3f, -.07f}, {bx1 - R - .2f, 2.55f, .28f}, .02f);
        auto m = group("Recirculation pump", drive, sludge).to(bx1 - 1.05f, -by - 1.6f, .1f);
        m.of(steel).box({0, 0, .06f}, {1.5f, .55f, .12f}, .006f);
        m.to(.3f, 0, .4f).motor(.17f, .62f, black);
        m.in(at({-.42f, 0, .4f}) * Mat4::rotation_y(kHalfPi))
            .turn({{0, -.13f}, {.24f, -.12f}, {.27f, 0}, {.24f, .12f}, {.09f, .16f}, {.07f, .32f}}, 32, true);
        m.pipe({{-.42f, .14f, .55f}, {-.42f, .14f, .95f}, {-.42f, 1.7f, .95f}}, .075f, .15f, 18);
        // Man-door in the lowest lift of panels.
        Vec3 d = radial(deg_to_rad(222));
        auto h = group("Tank manway", steel, wall).in(facing(d * R + Z * 1.15f, d));
        h.drum(.5f, .5f, -.05f, .06f, 40);
        h.drum(.42f, .42f, .06f, .11f, 40);
        for (int i = 0; i < 16; ++i)
            bolt(h.frame.transform_point(radial(kTwoPi * i / 16, .46f, .06f)), d, .014f, wall, i % 4 == 0);
        h.of(zinc).pipe({{-.56f, .1f, .02f}, {-.56f, .1f, .2f}, {-.1f, .1f, .2f}}, .025f, .08f, 10);
    }

    void grounds_() {
        Vec2 half(R + 12.5f);
        Vec3 d = radial(gas), side = cross(Z, d);
        auto outside = [=, this](float x, float y) {
            float tank = std::hypot(x, y) - R,
                  room = std::max(std::abs(x - .5f * (bx0 + bx1)) - .5f * (bx1 - bx0), std::abs(y) - by);
            return std::min(tank, room);
        };
        auto stone = [=, this](float x, float y) {
            float u = x * d.x + y * d.y, v = std::abs(x * side.x + y * side.y);
            float track = std::max({v - .6f, u - flareAt, -u}), pad_ = std::max(std::abs(u - flareAt), v) - 1.35f;
            float path = std::max(std::abs(x - bx0 - 5.05f) - 1.35f, -y);
            return smoothstep(.25f, -.25f, std::min({outside(x, y) - 1.35f, track, pad_, path}));
        };
        grounds(grade, {}, half, .22f, stone, [=](float x, float y) { return outside(x, y) < -.4f; }, flat);
        gravel(chips, {}, Vec2(R + 7), 16000, .018f,
               [=](float x, float y) { return outside(x, y) < .03f ? 0 : std::max(stone(x, y), .02f); });
        turf(
            grass, {}, half, 11, [=](float x, float y) { return outside(x, y) < .1f ? 0 : 1 - .97f * stone(x, y); },
            flat);
        pad({}, {half.x + 1, half.y + 1, 1}, 0, 5, B::MossLichen);
        dig({}, {.68f * R, .68f * R, 1}, -.6f, .4f, B::DampSoil);
        terrain(58, 40, .5f * H);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "anaerobic_digester_dome";
    out.category = "structure.utility";
    Digester d(out, seed, env, params);
    d.tank();
    d.holder();
    d.spiral();
    d.building();
    d.gasLine();
    d.burner();
    d.pipework();
    d.grounds_();
    d.close({{-d.flareAt - .6f, -d.R - 1, 0}, {d.bx1 + .3f, d.R + 1.2f, d.H + d.rise + .9f}},
            2450 * kTwoPi * d.R * d.H * .32 + 260000);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "anaerobic_digester_dome", "structure.utility",
    "Precast concrete sludge digester with membrane gas-holder dome, spiral stair, control building and flare",
    generate)
