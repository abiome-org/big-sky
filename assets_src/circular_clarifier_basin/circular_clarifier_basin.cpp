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
    // One square metre of bar grating, bearing bars along local X. Scaled to fit.
    void grating(const Mat4& xf, float lx, float ly, MaterialId mat, PartId part) {
        uint32_t id = item("Bar grating", mat, part, [](Rig a) {
            for (int i = 0; i < 26; ++i) a.box({0, (i + .5f) / 26 - .5f, -.016f}, {.994f, .006f, .032f});
            for (int i = 0; i < 10; ++i) a.box({(i + .5f) / 10 - .5f, 0, -.004f}, {.007f, .994f, .007f});
            for (float s : sides) a.box({s * .495f, 0, -.016f}, {.006f, .994f, .034f});
        });
        int nx = std::max(1, int(std::round(lx))), ny = std::max(1, int(std::round(ly)));
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                Rng r(seed.child("grating", placed[id].count()));
                InstanceState st;
                st.part_override = part;
                st.tint_scale = Vec3(1 - .22f * wear * r.uniform());
                place(id,
                      xf * at({((i + .5f) / nx - .5f) * lx, ((j + .5f) / ny - .5f) * ly, .003f * r.uniform()}) *
                          Mat4::scale({lx / nx, ly / ny, 1}),
                      st);
            }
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
    // Wet biofilm banded about the operating level, h metres above it.
    Skin film(Skin s, float h, float along, float reach = .16f) const {
        float ragged =
            .06f * gradient_noise({along * 4, 1.7f, phase.x}) + .035f * gradient_noise({along * 19, h * 3, phase.y});
        float wet = smoothstep(reach, reach * .35f, h + ragged),
              scum = smoothstep(.055f, .015f, std::abs(h - .035f + .4f * ragged));
        float lush = .5f + .5f * gradient_noise({along * 1.3f, h * 4, phase.z});
        Vec3 slime = lerp(Vec3{.035f, .034f, .02f}, {.045f, .072f, .018f}, lush);
        Vec3 c = lerp(s.c.xyz(), slime, .93f * wet);
        c = lerp(c, {.2f, .17f, .115f}, .5f * scum);
        s.c = {c, lerpf(s.c.w, .1f + .16f * lush, wet)};
        s.damp = std::max(s.damp, .7f * wet);
        return s;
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
    // Circular excavation: a fan of troughs shapes the grade, and a vertical bore opens the surface.
    void well(Vec3 c, float r, float level) {
        constexpr int fan = 12;
        float half = kPi / (2 * fan);
        for (int i = 0; i < fan; ++i) {
            auto& t = dig(c, {r * std::cos(half), r * std::sin(half), 1}, level, 0, B::DampSoil);
            t.axis_x = radial(kPi * i / fan);
            t.axis_y = cross(Z, t.axis_x);
        }
        CutoutVolume bore;
        bore.kind = Kind::TunnelHole;
        bore.center = {c.x, c.y, .5f * level};
        bore.axis_x = Z;
        bore.axis_y = X;
        bore.radius = r;
        bore.half_extents = {.5f * std::abs(level) + 2, r, r};
        out.cutouts.push_back(bore);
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

// Secondary clarifier. Mixed liquor rises in the centre column, spreads under the
// feedwell skirt and leaves over a V-notch weir into the launder at the wall.
struct Clarifier : Site {
    using Site::Site;
    float R = .5f * clampf(params.get_float("diameter", 18), 10, 40);
    float wall = .36f, top = clampf(params.get_float("wall_height", .62f), .3f, 2.5f);
    float level = top - .56f, weir = R - .64f, baffle = R - 1.02f, drum = .205f * R;
    float deck = top + .47f, azimuth = deg_to_rad(params.get_float("bridge_azimuth", 34));
    Vec3 chamber = radial(azimuth - 1.62f, R + wall + 1.25f);
    PartId shell = out.register_part("Cast tank wall", "clarifier.wall");
    PartId launder = out.register_part("Effluent launder and V-notch weir", "clarifier.weir");
    PartId water = out.register_part("Settled water", "water.basin");
    PartId solids = out.register_part("Suspended solids and scum", "water.sludge");
    PartId inlet = out.register_part("Feedwell and centre column", "clarifier.feedwell");
    PartId bridge = out.register_part("Rotating scraper bridge", "clarifier.bridge");
    PartId rail = out.register_part("Handrail", "infrastructure.barrier");
    PartId gear = out.register_part("Traction drive and controls", "clarifier.drive");
    PartId box = out.register_part("Effluent chamber", "clarifier.chamber");
    PartId grade = out.register_part("Grounds", "ground.lawn");
    PartId chips = out.register_part("Stone apron", "ground.gravel");
    PartId grass = out.register_part("Mown grass", "vegetation.grass");
    MaterialId coated = finish("coal_tar_epoxy", {.17f, .185f, .165f}, .2f, .5f, 0, .15f);
    MaterialId rubber = finish("tyre_rubber", {.024f, .023f, .022f}, .035f, .85f);
    MaterialId foam = earthen("scum_float", B::PineDuffLitter, D::SoilGravel, {.27f, .2f, .115f}, .3f, .2f, 30);

    MaterialId effluent() {
        auto m = out.custom_materials.get(mat_id(B::ShallowWater));
        m.name = "clarified_effluent";
        m.reflectance = Spectrum12::from_rgb_and_nir({.016f, .021f, .009f}, .003f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.4f, .4f, .22f}, .02f);
        m.bump_strength = .05f + .05f * env.wind_damage;
        return out.custom_materials.register_material(m);
    }

    void tank() {
        float in = R, ro = R + wall;
        std::vector<Vec2> section = dense<Vec2>(
            {{ro, -1}, {ro, top - .025f}, {ro - .025f, top}, {in + .025f, top}, {in, top - .025f}, {in, level - .9f}},
            .055f);
        shop.push_back(turned("Tank wall", concrete, shell, section, int(kTwoPi * ro / .07f), [&](Vec3 p, float a) {
            float r = std::hypot(p.x, p.y), along = a * R;
            Skin s{p, {}};
            bool crown = p.z > top - .02f;
            if (crown) {
                s.c = slab(p);
                // The traction wheels polish and blacken their track. Construction joints are sealed.
                float track = smoothstep(.13f, .05f, std::abs(r - R - .5f * wall));
                float skid = .5f + .5f * gradient_noise(phase + Vec3{along * .8f, r * 9, 0});
                Vec3 c = lerp(s.c.xyz(), {.074f, .07f, .062f}, (.35f + .5f * wear) * track * skid);
                c = lerp(c, {.035f, .034f, .032f}, crease(along, kTwoPi * R / 12, .05f));
                s.c = {c, luminance(c) * 1.1f};
                return s;
            }
            s.c = cast(p, along, top - p.z);
            if (r < R + .01f) return film(s, p.z - level + .24f, along, .12f);
            // Splash and wicking darken the foot of the exposed face.
            float foot = smoothstep(.3f, .02f, p.z + .1f * gradient_noise(phase + p * 3));
            Vec3 c = lerp(s.c.xyz(), {.085f, .082f, .052f}, .6f * wear * foot);
            s.c = {c, luminance(c) * 1.3f};
            return s;
        }));
    }

    void effluentWeir() {
        auto a = group("Launder trough", stainless, launder);
        float floor = level - .47f;
        // Trough skirt and floor. The plate above it is adjusted on slotted bolts.
        std::vector<Vec2> trough = dense<Vec2>({{R - .002f, floor - .006f},
                                                {weir - .006f, floor - .006f},
                                                {weir - .006f, level - .06f},
                                                {weir, level - .06f},
                                                {weir, floor},
                                                {R - .002f, floor}},
                                               .07f);
        std::reverse(trough.begin(), trough.end());
        shop.push_back(turned("Launder trough", stainless, launder, trough, 260, [&](Vec3 p, float t) {
            Skin s{p, {.41f, .4f, .38f, .43f}};
            return film(s, p.z - level + .22f, t * weir, .1f);
        }));
        int notches = int(kTwoPi * weir / .15f);
        constexpr Vec2 tooth[] = {{0, .062f}, {.13f, .062f}, {.5f, -.012f}, {.87f, .062f}};
        Mesh plate;
        plate.name = "V-notch weir";
        plate.default_material = stainless;
        plate.default_part = launder;
        for (int side = 0; side < 2; ++side) {
            uint32_t base = plate.positions.size();
            for (int i = 0; i < notches * 4; ++i) {
                Vec2 q = tooth[i % 4];
                float t = kTwoPi * (i / 4 + q.x) / notches, r = weir - .008f - .004f * side;
                float slip = .0025f * gradient_noise({t * 6, 2, phase.x});
                for (float z : {level - .13f, level - .03f, level + q.y + slip}) {
                    Skin s = film({radial(t, r, z), {.41f, .4f, .38f, .43f}}, z - level + .06f, t * weir, .05f);
                    plate.positions.push_back(s.p);
                    plate.vertex_albedo.push_back(s.c);
                }
                uint32_t k = base + 3 * i, n = base + 3 * ((i + 1) % (notches * 4));
                for (int j = 0; j < 2; ++j) {
                    uint32_t p0 = k + j, p1 = n + j, p2 = n + j + 1, p3 = k + j + 1;
                    if (side) std::swap(p1, p3);
                    plate.indices.insert(plate.indices.end(), {p0, p3, p2, p0, p2, p1});
                }
            }
        }
        geom_ops::compute_normals(plate);
        shop.push_back(std::move(plate));
        for (int i = 0; i < notches; i += 4)
            bolt(radial(kTwoPi * i / notches, weir - .012f, level - .06f), -radial(kTwoPi * i / notches), .007f,
                 launder, false);

        // Every notch throws a thin nappe down the back of the plate.
        CurveSet nappe;
        nappe.name = "Weir nappe";
        nappe.type = CurveSet::CurveType::RoundBSpline;
        nappe.material = finish("aerated_water", {.4f, .42f, .37f}, .24f, .25f, 0, .5f);
        nappe.part = water;
        for (int i = 0; i < notches; ++i) {
            float t = kTwoPi * (i + .5f) / notches, w = .013f + .005f * value_noise({i * 3.1f, 1, phase.y});
            auto drop = [&](float out, float z) { return radial(t, weir + out, level + z); };
            nappe.add_strand({drop(-.012f, .002f), drop(.03f, -.012f), drop(.062f, -.09f), drop(.078f, -.23f)},
                             {w, w, w * .7f, w * .9f});
        }
        out.curves.push_back(std::move(nappe));

        // Scum baffle held off the weir on brackets, with the trough hung from the wall.
        shop.push_back(turned("Scum baffle", stainless, launder,
                              dense<Vec2>({{baffle, level - .3f},
                                           {baffle, level + .21f},
                                           {baffle - .006f, level + .21f},
                                           {baffle - .006f, level - .3f}},
                                          .05f),
                              300, [&](Vec3 p, float t) {
                                  return film({p, {.39f, .385f, .36f, .4f}}, p.z - level - .02f, t * baffle, .07f);
                              }));
        int hangers = int(kTwoPi * R / 1.45f);
        for (int i = 0; i < hangers; ++i) {
            float t = kTwoPi * i / hangers;
            auto h = a.in(Mat4::rotation_z(t));
            h.bar({baffle, 0, level + .15f}, {R, 0, level + .15f}, .045f, .008f);
            h.bar({weir, 0, level + .15f}, {weir, 0, level - .1f}, .04f, .006f, X);
            h.box({R - .006f, 0, level + .11f}, {.012f, .12f, .16f}, .002f);
            for (float s : sides)
                bolt(radial(t, R - .012f, level + .11f) + cross(Z, radial(t)) * (.04f * s), -radial(t), .009f, launder,
                     wear > .5f);
        }
        // Skimmings leave by a ramped box let into the baffle.
        auto s = a.in(Mat4::rotation_z(azimuth + 2.5f));
        for (float y : sides)
            s.bar({baffle - .85f, .48f * y, level - .02f}, {baffle, .48f * y, level - .02f}, .006f, .3f);
        s.in(at({baffle - .95f, 0, level - .01f}) * Mat4::rotation_y(.21f)).box({}, {.46f, .96f, .006f});
        s.bar({baffle - .02f, -.48f, level - .02f}, {baffle - .02f, .48f, level - .02f}, .006f, .3f);
        s.of(rubber).box({baffle - .42f, 0, level - .14f}, {.8f, .95f, .01f});
        s.pipe({{baffle - .4f, 0, level - .15f}, {baffle - .4f, 0, level - .8f}, {R, 0, level - .8f}}, .08f, .15f);
    }

    void basin() {
        MaterialId clear = effluent();
        auto wave = [&](Vec3 p) {
            return .0022f * gradient_noise(phase + p * 2.3f) + .0014f * gradient_noise(phase + p * 7);
        };
        auto disc = [&](const char* name, MaterialId mat, PartId part, float r0, float r1, int rings, auto paint) {
            shop.push_back(sheet(name, mat, part, 360, rings, true, [&, r0, r1](float u, float v) {
                return paint(radial(kTwoPi * u, lerpf(r1, r0, v)), kTwoPi * u);
            }));
        };
        auto surface = [&](Vec3 p, float) {
            p.z = level + wave(p);
            return Skin{p, {.016f, .021f, .009f, .003f}};
        };
        disc("Settled water", clear, water, drum + .008f, weir - .012f, 50, surface);
        disc("Feedwell water", clear, water, .5f, drum - .008f, 16, surface);
        disc("Launder water", clear, water, weir, R - .001f, 6, [&](Vec3 p, float t) {
            p.z = level - .2f + .008f * gradient_noise(Vec3{t * 60, std::hypot(p.x, p.y) * 9, 1});
            return Skin{p, {.016f, .021f, .009f, .003f}};
        });
        // The visible depth ends where the floc thickens. Rake arms drag it into trailing spirals.
        MaterialId floc = earthen("activated_floc", B::DampSoil, D::None, {.1f, .1f, .055f}, .05f, 0, 1);
        disc("Floc horizon", floc, solids, .3f, R - .001f, 70, [&](Vec3 p, float t) {
            float r = std::hypot(p.x, p.y), spiral = t - azimuth + 1.9f * std::log(std::max(.4f, r) / R);
            Vec3 q{std::cos(spiral) * 2.6f, std::sin(spiral) * 2.6f, r * .62f};
            float cloud = fbm(phase + q, 4), curl = fbm(phase + p * .9f, 4);
            float boil = smoothstep(drum * 1.9f, drum * .9f, r), rising = smoothstep(.1f, .5f, cloud + .5f * curl);
            Vec3 c = lerp(Vec3{.078f, .076f, .04f}, {.165f, .132f, .075f}, saturate(.32f + .75f * cloud + .35f * boil));
            c = c * (1 + .35f * curl) + Vec3{.05f, .042f, .02f} * rising;
            p.z = level - .42f - .2f * smoothstep(drum, .8f * R, r) * smoothstep(R, .85f * R, r) + .1f * cloud;
            if (r > weir) p.z = level - .46f, c = Vec3{.24f, .225f, .15f} * (1 + .4f * curl);
            return Skin{p, {c, .05f}};
        });
        // Scum gathers ahead of the skimmer blade, against the baffle and inside the feedwell.
        auto float_ = [&](const char* name, float r0, float r1, int nr, auto amount) {
            int n = int(kTwoPi * r1 / .045f);
            shop.push_back(sheet(name, foam, solids, n, nr, true, [&](float u, float v) {
                float t = kTwoPi * u, r = lerpf(r1, r0, v);
                Vec3 p = radial(t, r), q = phase + p;
                float clump = fbm(q * 1.9f, 4) + .45f * fbm(q * 9, 3), froth = value_noise(q * 34);
                float cover = amount(p, r, t) + .95f * clump;
                Vec3 c = lerp(Vec3{.14f, .098f, .05f}, {.36f, .29f, .19f},
                              saturate(.4f + .9f * clump + .4f * (froth - .5f)));
                c = lerp(Vec3{.052f, .047f, .024f}, c, smoothstep(.5f, .82f, cover));
                p.z = level + .003f + smoothstep(.5f, .8f, cover) * (.006f + .012f * froth);
                return Skin{p, {c, .26f + .2f * c.x}, 0, .25f, cover > .5f};
            }));
        };
        auto ahead = [&](float t) {
            float d = std::remainder(t - azimuth - .1f, kTwoPi);
            return d < 0 ? d + kTwoPi : d;
        };
        float_("Baffle scum", baffle - 1.25f, baffle - .015f, 28, [&](Vec3, float r, float t) {
            return .75f * smoothstep(.6f, .0f, baffle - r) + .7f * std::exp(-2.6f * ahead(t)) -
                   .55f * smoothstep(.3f, 1.2f, baffle - r) - .28f;
        });
        float_("Feedwell froth", .52f, drum - .012f, 32, [&](Vec3 p, float r, float) {
            return .32f + .4f * smoothstep(.35f, 0, drum - r) + .3f * fbm(phase + p * .8f, 2);
        });
    }

    void centre() {
        auto a = group("Feedwell and column", coated, inlet);
        a.of(concrete).drum(.46f, .46f, level - 1, top + .16f, 40);
        a.turn({{.0f, top + .16f},
                {.62f, top + .16f},
                {.62f, top + .21f},
                {.55f, top + .21f},
                {.55f, deck - .12f},
                {0, deck - .12f}},
               40);
        shop.push_back(turned(
            "Feedwell skirt", coated, inlet,
            dense<Vec2>(
                {{drum, level - .5f}, {drum, level + .4f}, {drum - .008f, level + .4f}, {drum - .008f, level - .5f}},
                .035f),
            190, [&](Vec3 p, float t) {
                float drop = level + .4f - p.z,
                      run = gradient_noise({t * 23, drop, phase.x}) + .4f * gradient_noise({t * 71, drop * 2, 4});
                float bleed = wear * smoothstep(.1f, .55f, run + .5f * crease(t * drum, .97f, .05f));
                Vec3 c = lerp(Vec3{.17f, .185f, .165f} * (1 + .2f * fbm(phase + p * 3, 3)), {.19f, .085f, .034f},
                              .75f * bleed);
                return film({p, {c, .2f}}, p.z - level, t * drum, .09f);
            }));
        a.in(at({0, 0, level + .4f})).hoop(drum, .022f, 120, 6);
        // Radial spreaders keep the skirt round and hang it from the turntable.
        for (int i = 0; i < 4; ++i) {
            Vec3 d = radial(azimuth + kPi * .25f + kHalfPi * i);
            a.rod(d * .5f + Z * (level + .33f), d * drum + Z * (level + .33f), .03f, 10);
            a.rod(d * .58f + Z * (deck - .2f), d * drum + Z * (level + .4f), .012f);
        }
    }

    void scraper() {
        Mat4 pose = Mat4::rotation_z(azimuth);
        auto a = group("Bridge trusses", zinc, bridge).in(pose);
        float end = R + wall + .12f, half = .56f, chord = deck + 1.08f, soffit = deck - .19f;
        int bays = std::max(6, int(std::round((end + .2f) / 1.05f)));
        float step = (end - 1.05f) / (bays - 1);
        auto node = [&](int i) { return 1.05f + step * i; };
        for (float s : sides) {
            float y = s * half;
            a.bar({-.6f, y, soffit}, {end, y, soffit}, .075f, .15f);
            a.bar({1.05f, y, chord}, {end, y, chord}, .06f, .06f);
            a.bar({1.05f, y, deck + .55f}, {end, y, deck + .55f}, .035f, .035f);
            a.bar({1.05f, y, deck + .06f}, {end, y, deck + .06f}, .006f, .12f);
            for (int i = 0; i < bays; ++i) {
                a.bar({node(i), y, soffit}, {node(i), y, chord}, .05f, .05f, X);
                if (i + 1 < bays) {
                    bool up = i % 2;
                    a.bar({node(i), y + s * .022f, up ? soffit + .05f : chord - .03f},
                          {node(i + 1), y + s * .022f, up ? chord - .03f : soffit + .05f}, .008f, .05f);
                    a.box({node(i + (up ? 0 : 1)), y + s * .03f, soffit + .1f}, {.17f, .008f, .15f}, .002f);
                }
            }
        }
        for (int i = 0; i < bays; ++i) {
            a.bar({node(i), -half, soffit + .02f}, {node(i), half, soffit + .02f}, .05f, .09f);
            if (i + 1 < bays)
                a.rod({node(i), (i % 2 ? 1.f : -1.f) * half, soffit - .04f},
                      {node(i + 1), (i % 2 ? -1.f : 1.f) * half, soffit - .04f}, .011f, 6);
        }
        grating(pose * at({(1.05f + end) * .5f, 0, deck}), end - 1.05f, 2 * half - .08f, alloy, bridge);

        // The pivot end widens into a railed platform around the slip ring.
        a.turn({{0, deck - .1f},
                {1.16f, deck - .1f},
                {1.16f, deck - .02f},
                {1.13f, deck - .02f},
                {1.13f, deck - .004f},
                {0, deck - .004f}},
               40);
        Path rim;
        for (int i = 0; i <= 30; ++i) rim.push_back(radial(lerpf(.54f, kTwoPi - .54f, i / 30.f), 1.12f, deck));
        a.of(alloy).as(rail).guard(rim, 1.05f);
        auto kit = group("Bridge controls", panel, gear).in(pose);
        kit.of(steel).drum(.16f, .16f, deck, deck + .28f, 24);
        kit.of(yellow).drum(.2f, .19f, deck + .28f, deck + .52f, 28);
        kit.of(black).turn({{.2f, deck + .52f}, {.14f, deck + .57f}, {0, deck + .57f}}, 28);
        kit.box({-.74f, 0, deck + .82f}, {.3f, .72f, .95f}, .012f);
        kit.of(alloy).box({-.74f, 0, deck + 1.32f}, {.38f, .82f, .02f}, .004f);
        for (float y : sides) kit.of(steel).box({-.74f, .3f * y, deck + .17f}, {.06f, .06f, .34f});
        kit.of(black).box({-.587f, 0, deck + .84f}, {.006f, .008f, .86f});
        for (float y : {-.12f, 0.f, .12f})
            kit.of(y ? black : orange)
                .in(at({-.585f, .18f + y, deck + 1.06f}) * Mat4::rotation_y(kHalfPi))
                .drum(.018f, .018f, 0, .02f, 10);
        kit.of(zinc).pipe({{-.55f, -.25f, deck + .5f},
                           {-.5f, -.62f, deck + .1f},
                           {.9f, -.62f, deck + .02f},
                           {end - .1f, -.62f, deck + .02f}},
                          .017f, .1f, 8);

        // End carriage on the wall crown, with one driven wheel.
        float mid = R + .5f * wall, axle = top + .2f;
        auto c = group("End carriage", drive, gear).in(pose);
        c.box({mid, 0, soffit - .11f}, {.24f, 2.3f, .14f}, .008f);
        for (float s : sides) {
            auto w = c.to(mid, .93f * s, axle);
            auto spin = w.in(Mat4::rotation_y(kHalfPi));
            spin.of(rubber).turn(
                {{.13f, -.07f}, {.185f, -.07f}, {.203f, -.05f}, {.203f, .05f}, {.185f, .07f}, {.13f, .07f}}, 36);
            spin.of(yellow).turn({{0, -.05f}, {.13f, -.05f}, {.13f, .05f}, {.05f, .06f}, {0, .06f}}, 24);
            for (float e : sides) w.box({.105f * e, 0, .02f}, {.02f, .22f, .34f}, .003f);
            w.of(steel).in(Mat4::rotation_y(kHalfPi)).drum(.028f, .028f, -.15f, .15f, 12);
            w.of(zinc).box({0, .27f * s, -.13f}, {.2f, .012f, .11f});
        }
        auto g = c.to(mid + .32f, .93f, axle);
        g.box({-.08f, 0, 0}, {.17f, .24f, .28f}, .02f);
        g.in(at({.02f, 0, .06f}) * Mat4::rotation_z(kPi)).to(-.29f, 0, 0).motor(.105f, .4f, black);

        // Stub legs carry the skimmer and sludge rake below the walkway.
        auto under = group("Skimmer and rake", stainless, bridge).in(pose);
        for (float x = drum + .7f; x < baffle - .4f; x += 1.75f)
            for (float s : sides) {
                under.bar({x, s * .46f, soffit}, {x, s * .46f, level - .7f}, .05f, .05f, X);
                if (s > 0) under.rod({x, .46f, soffit - .02f}, {x, -.46f, level + .06f}, .012f, 6);
            }
        under.bar({drum + .14f, .56f, level + .02f}, {baffle - .06f, .72f, level + .02f}, .008f, .2f);
        under.of(rubber).bar({drum + .14f, .572f, level - .03f}, {baffle - .06f, .732f, level - .03f}, .012f, .15f);
        for (float x = drum + .7f; x < baffle - .4f; x += 1.75f)
            under.bar({x, .46f, level + .16f}, {x, .63f, level + .07f}, .03f, .008f);

        // Boarding steps travel with the carriage.
        auto st = a.as(bridge);
        for (float s : sides) {
            st.bar({end, s * .33f, deck - .06f}, {end + .5f, s * .33f, .12f}, .01f, .14f);
            Path grip{{end - .05f, s * .5f, chord},
                      {end + .1f, s * .4f, chord},
                      {end + .62f, s * .34f, 1.0f},
                      {end + .58f, s * .34f, .3f}};
            st.of(alloy).as(rail).pipe(grip, .019f, .12f, 10);
        }
        int treads = std::max(2, int(std::ceil(deck / .24f)) - 1);
        for (int i = 1; i <= treads; ++i) {
            float t = float(i) / (treads + 1);
            st.of(alloy).box({end + .5f * t, 0, lerpf(deck, .1f, t)}, {.2f, .65f, .03f}, .004f);
        }
        // Lifebuoy and work light, both scaled to the people who use them.
        auto b = group("Bridge fittings", orange, gear).in(pose);
        auto ring = b.in(at({node(2) + .5f * step, -half - .07f, deck + .62f}) * Mat4::rotation_x(kHalfPi));
        ring.hoop(.29f, .055f, 40, 12);
        for (int i = 0; i < 4; ++i)
            ring.of(panel).in(Mat4::rotation_z(kHalfPi * i + .6f)).to(.29f, 0, 0).box({}, {.12f, .07f, .118f}, .02f);
        b.of(zinc).pipe(
            {{.95f, half + .02f, deck}, {.95f, half + .02f, deck + 3.1f}, {1.5f, half + .02f, deck + 3.35f}}, .032f,
            .25f, 12);
        b.of(panel)
            .in(at({1.66f, half + .02f, deck + 3.38f}) * Mat4::rotation_y(-.1f))
            .box({}, {.46f, .2f, .07f}, .02f);
    }

    void outlet() {
        auto a = group("Effluent chamber", concrete, box).in(at(chamber) * Mat4::rotation_z(azimuth - 1.62f));
        float h = top - .18f;
        for (float s : sides) {
            a.box({.95f * s, 0, .5f * h - .5f}, {.22f, 2.12f, h + 1}, .02f);
            a.box({0, .95f * s, .5f * h - .5f}, {1.7f, .22f, h + 1}, .02f);
        }
        a.of(mat_id(B::DarkInterior)).box({0, 0, h - .7f}, {1.7f, 1.7f, .1f});
        a.of(zinc).box({-.44f, 0, h - .015f}, {.8f, 1.72f, .03f}, .004f);
        for (float s : sides) a.of(steel).box({-.44f, .6f * s, h + .008f}, {.16f, .05f, .02f}, .004f);
        grating(a.frame * at({.43f, 0, h}), .86f, 1.72f, zinc, box);
        for (int i = 0; i < 12; ++i) {
            float t = (i % 6) / 5.f - .5f;
            bolt(a.frame.transform_point({(i < 6 ? -.95f : .95f), 1.9f * t, h}), Z, .008f, box, i % 3 == 0);
        }
        // Sluice gate stand.
        auto g = group("Sluice operator", drive, box).in(a.frame * at({.96f, .35f, h}));
        g.box({0, 0, .02f}, {.22f, .3f, .04f}, .004f);
        g.drum(.075f, .055f, .04f, .82f, 20);
        g.drum(.12f, .1f, .82f, .98f, 20);
        g.of(steel).drum(.02f, .02f, .9f, 1.42f, 10);
        g.of(yellow).to(0, 0, 1.03f).wheel(.27f);
    }

    void grounds_() {
        auto r = [](float x, float y) { return std::hypot(x, y); };
        float ro = R + wall, half = R + 10.5f;
        Vec3 u = radial(azimuth - 1.62f), v = cross(Z, u);
        auto box_ = [=, this](float x, float y, float grow) {
            Vec3 d = Vec3{x, y, 0} - chamber;
            return std::max(std::abs(dot(d, u)), std::abs(dot(d, v))) < 1.06f + grow;
        };
        auto stone = [=](float x, float y) {
            return std::max(smoothstep(ro + 1.15f, ro + .75f, r(x, y)), box_(x, y, .35f) ? 1.f : 0.f);
        };
        auto hole = [=](float x, float y) { return r(x, y) < ro - .24f || box_(x, y, -.25f); };
        grounds(grade, {}, Vec2(half), .2f, stone, hole, flat);
        gravel(chips, {}, Vec2(ro + 1.7f), 15000, .018f, [=](float x, float y) {
            return r(x, y) < ro + .03f || box_(x, y, 0) ? 0 : std::max(stone(x, y), .03f);
        });
        turf(
            grass, {}, Vec2(half), 15,
            [=](float x, float y) { return r(x, y) < ro + .1f || box_(x, y, .1f) ? 0 : 1 - .97f * stone(x, y); }, flat);
        pad({}, {half + 1, half + 1, 1}, 0, 4, B::MossLichen);
        well({}, ro - .14f, level - 1.4f);
        auto& c = dig(chamber, {.95f, .95f, 1}, -1, 0, B::DampSoil);
        c.axis_x = u;
        c.axis_y = v;
        terrain(48, 30, 1);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "circular_clarifier_basin";
    out.category = "structure.utility";
    Clarifier c(out, seed, env, params);
    c.tank();
    c.effluentWeir();
    c.basin();
    c.centre();
    c.scraper();
    c.outlet();
    c.grounds_();
    float reach = c.R + 1.1f;
    c.close({{-reach, -reach, 0}, {reach, reach, c.deck + 1.5f}}, 2400 * kTwoPi * c.R * c.wall * 4.2 + 14000);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("circular_clarifier_basin", "structure.utility",
                    "Recessed circular wastewater clarifier with V-notch launder, feedwell and rotating scraper bridge",
                    generate)
