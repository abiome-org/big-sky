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
    // Open flight between two landings, with plate treads and a rail on the chosen sides.
    void stair(Vec3 a, Vec3 b, float wide, bool left = true, bool right = true) const {
        Vec3 run = b - a;
        float rise = run.z;
        run.z = 0;
        Vec3 u = normalize(run), v = cross(Z, u);
        int n = std::max(2, int(std::round(rise / .185f)));
        for (int i = 1; i < n; ++i) {
            Vec3 c = a + run * ((i - .5f) / n) + Z * (rise * i / n);
            in(Mat4::from_basis(u, v, Z, c)).box({0, 0, -.018f}, {.262f, wide, .036f}, .004f);
        }
        for (float s : sides) {
            Vec3 o = v * (s * (wide * .5f + .008f));
            bar(a + o - Z * .06f, b + o - Z * .06f, .012f, .23f);
            if (s > 0 ? left : right) {
                Path top, mid;
                int posts = std::max(1, int(std::ceil(length(b - a) / 1.4f)));
                for (int i = 0; i <= posts; ++i) {
                    Vec3 c = lerp(a, b, float(i) / posts) + o;
                    rod(c, c + Z * .98f, .02f);
                    top.push_back(c + Z * .98f);
                    mid.push_back(c + Z * .52f);
                }
                pipe(top, .021f, 0, 10);
                pipe(mid, .018f, 0, 8);
            }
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

// Conventional activated sludge: two parallel lanes share a divider wall. Surface
// aerators and coarse-bubble drops keep the mixed liquor in suspension under froth.
struct Aeration : Site {
    using Site::Site;
    float hx = .5f * clampf(params.get_float("length", 22), 12, 60),
          hy = .5f * clampf(params.get_float("width", 10), 7, 24);
    float top = clampf(params.get_float("wall_height", 1.25f), .6f, 3), level = top - .62f;
    float wall = .35f, walk = 1.02f, spine = .66f, lip = .2f, lane = .5f * (hy - walk + spine);
    float header = top + .72f;
    int count = std::clamp(int(std::round(params.get_float("aerators_per_lane", 2))), 1, 5);
    PartId shell = out.register_part("Cast basin walls", "basin.wall");
    PartId deck = out.register_part("Concrete walkways", "basin.walkway");
    PartId water = out.register_part("Mixed liquor", "water.basin");
    PartId froth = out.register_part("Biological froth", "water.foam");
    PartId rail = out.register_part("Handrail", "infrastructure.barrier");
    PartId rotor = out.register_part("Surface aerators", "basin.aerator");
    PartId bridge = out.register_part("Aerator platforms", "basin.platform");
    PartId air = out.register_part("Blower air header and drops", "basin.air_pipe");
    PartId valves = out.register_part("Throttling valves", "basin.valve");
    PartId blower = out.register_part("Blower packages", "basin.blower");
    PartId steps = out.register_part("Access stair", "basin.stair");
    PartId grade = out.register_part("Grounds", "ground.lawn");
    PartId chips = out.register_part("Stone apron", "ground.gravel");
    PartId grass = out.register_part("Mown grass", "vegetation.grass");
    MaterialId enamel = finish("air_main_enamel", {.13f, .27f, .33f}, .34f, .42f, 0, .3f);

    float aerator(int i) const { return 2 * (hx - walk) * ((i + .5f) / count - .5f); }
    // Distance to the nearest rotor shaft within one lane.
    float shaft(float x, float y) const {
        float d = 1e9f;
        for (int i = 0; i < count; ++i) d = std::min(d, std::hypot(x - aerator(i), std::abs(y) - lane));
        return d;
    }

    // Vertical face from a to b, seen with b on the right.
    template <class F> void face(const char* name, Vec3 a, Vec3 b, float lo, float hi, float step, F paint) {
        Vec3 d = b - a;
        float l = length(d);
        shop.push_back(sheet(name, concrete, shell, std::max(1, int(l / step)), std::max(1, int((hi - lo) / step)),
                             false, [&](float u, float v) {
                                 Vec3 p = a + d * u;
                                 p.z = lerpf(lo, hi, v);
                                 return paint(Skin{p, cast(p, u * l + dot(a, normalize(d)), top - p.z)}, u * l);
                             }));
    }

    void walls() {
        float ox = hx - .06f, oy = hy - .06f, ix = ox - wall, iy = oy - wall, c = .5f * wall;
        auto outside = [&](Skin s, float) {
            float foot = smoothstep(.34f, .02f, s.p.z + .13f * gradient_noise(phase + s.p * 2.6f));
            // Froth overtops the kerb in places and dries on the outside face.
            float spill = wear * smoothstep(.3f, .6f, gradient_noise(phase + s.p * Vec3{1.7f, 1.7f, .16f}));
            Vec3 k = lerp(lerp(s.c.xyz(), {.088f, .084f, .055f}, .65f * wear * foot), {.13f, .1f, .062f}, .55f * spill);
            s.c = {k, luminance(k) * 1.25f};
            return s;
        };
        auto inside = [&](Skin s, float along) { return film(s, s.p.z - level - .06f, along, .2f); };
        Vec3 q[] = {{-ox, -oy, 0}, {ox, -oy, 0}, {ox, oy, 0}, {-ox, oy, 0}};
        for (int i = 0; i < 4; ++i) face("Outer face", q[i], q[(i + 1) % 4], -.9f, top - lip + .01f, .07f, outside);
        for (float s : sides) {
            float n = s > 0 ? c : -iy, f = s > 0 ? iy : -c;
            Vec3 k[] = {{-ix, n, 0}, {-ix, f, 0}, {ix, f, 0}, {ix, n, 0}};
            for (int i = 0; i < 4; ++i)
                face("Wetted face", k[i], k[(i + 1) % 4], level - .5f, top - lip + .01f, .1f, inside);
        }
        // Buttresses line up with the panel joints.
        auto a = group("Buttresses", concrete, shell);
        int n = int(std::round(2 * hx / 3.66f));
        for (int i = 1; i < n; ++i)
            for (float s : sides) {
                float x = lerpf(-ox, ox, float(i) / n);
                a.box({x, s * (oy + .1f), .5f * (top - lip) - .45f}, {.3f, .24f, top - lip + .9f}, .018f, -.12f);
            }
    }

    bool open(float x, float y) const {
        return std::abs(x) < hx - walk && std::abs(y) > spine && std::abs(y) < hy - walk;
    }

    void walkways() {
        // Grid lines land on the slab edges, so the lane openings stay square.
        auto lines = [](std::vector<float> stops) {
            std::vector<Vec2> k;
            for (float s : stops) k.push_back({s, 0});
            return dense(k, .1f);
        };
        auto xs = lines({-hx, -hx + walk, hx - walk, hx}), ys = lines({-hy, -hy + walk, -spine, spine, hy - walk, hy});
        Mesh m =
            sheet("Walkway slab", concrete, deck, int(xs.size()) - 1, int(ys.size()) - 1, false, [&](float u, float v) {
                float x = xs[std::lround(u * (xs.size() - 1))].x, y = ys[std::lround(v * (ys.size() - 1))].x;
                Skin s{{x, y, top}, slab({x, y, top})};
                float spray = smoothstep(3.1f, 1.7f, shaft(x, y) + .7f * gradient_noise(phase + s.p * 1.9f));
                float joint = std::max(crease(x, 3.66f, .06f), std::abs(y) < spine ? 0.f : crease(y, 3.66f, .06f));
                float drip = smoothstep(.24f, 0, std::abs(std::abs(y) - spine)) *
                             smoothstep(0, .5f, gradient_noise(phase + s.p * 5));
                Vec3 c =
                    lerp(s.c.xyz(), {.092f, .082f, .055f}, saturate(.62f * spray + .42f * joint + .35f * wear * drip));
                s.c = {c, luminance(c) * 1.15f};
                s.damp = .55f * spray;
                return s;
            });
        std::vector<uint32_t> kept;
        for (size_t i = 0; i < m.indices.size(); i += 3) {
            Vec3 p = (m.positions[m.indices[i]] + m.positions[m.indices[i + 1]] + m.positions[m.indices[i + 2]]) / 3;
            if (!open(p.x, p.y)) kept.insert(kept.end(), m.indices.begin() + i, m.indices.begin() + i + 3);
        }
        m.indices = std::move(kept);
        shop.push_back(std::move(m));
        auto plain = [&](Skin s, float) {
            Vec3 c = lerp(s.c.xyz(), {.11f, .1f, .075f}, .3f * wear);
            s.c = {c, luminance(c) * 1.2f};
            return s;
        };
        auto fascia = [&](std::array<Vec3, 4> k, bool inward) {
            for (int i = 0; i < 4; ++i) {
                Vec3 a = k[i], b = k[(i + 1) % 4];
                face("Slab edge", inward ? b : a, inward ? a : b, top - lip, top, .1f, plain);
            }
        };
        fascia({{{-hx, -hy, 0}, {hx, -hy, 0}, {hx, hy, 0}, {-hx, hy, 0}}}, false);
        float x = hx - walk, y = hy - walk;
        for (float s : sides) {
            float lo = s > 0 ? spine : -y, hi = s > 0 ? y : -spine;
            fascia({{{-x, lo, 0}, {x, lo, 0}, {x, hi, 0}, {-x, hi, 0}}}, true);
        }
        auto under = group("Slab soffit", concrete, deck);
        for (float s : sides) {
            under.box({0, s * (hy - .5f * walk - .002f), top - lip - .01f}, {2 * hx - .01f, walk - .01f, .02f});
            under.box({s * (hx - .5f * walk - .002f), 0, top - lip - .01f}, {walk - .01f, 2 * hy - .01f, .02f});
        }
        under.box({0, 0, top - lip - .01f}, {2 * hx - .02f, 2 * spine - .01f, .02f});
    }

    void guards() {
        auto a = group("Aluminium guards", alloy, rail);
        float x = hx - .09f, y = hy - .09f, gate = .3f * hy;
        a.guard({{-x, gate + 1.05f, top}, {-x, y, top}, {x, y, top}, {x, -y, top}, {-x, -y, top}, {-x, gate, top}},
                1.55f);
        float ix = hx - walk + .08f, bay = 1.16f;
        for (float s : sides) {
            float n = s * (spine - .08f), f = s * (hy - walk + .08f);
            float from = -ix;
            for (int i = 0; i <= count; ++i) {
                float to = i < count ? aerator(i) - bay : ix;
                if (i == 0)
                    a.guard({{to, n, top}, {from, n, top}, {from, f, top}, {to, f, top}}, 1.55f);
                else if (i == count)
                    a.guard({{from, n, top}, {to, n, top}, {to, f, top}, {from, f, top}}, 1.55f);
                else
                    for (float k : {n, f}) a.guard({{from, k, top}, {to, k, top}}, 1.55f);
                if (i < count) from = aerator(i) + bay;
            }
        }
        auto st = group("Access stair", alloy, steps);
        st.stair({-hx - 1.95f, gate + .52f, .06f}, {-hx, gate + .52f, top}, .92f);
        st.of(concrete).box({-hx - 2.15f, gate + .52f, -.04f}, {.75f, 1.4f, .2f}, .015f);
    }

    void liquor() {
        MaterialId brew = finish("mixed_liquor", {.058f, .05f, .023f}, .045f, .1f, 0, 0);
        {
            auto m = out.custom_materials.get(brew);
            m.micro_detail = D::WaterRipple;
            m.bump_strength = .12f;
            m.bump_scale = 11;
            m.ior = 1.34f;
            out.custom_materials.set_material(m);
        }
        MaterialId head =
            earthen("biological_froth", B::PineDuffLitter, D::SoilGravel, {.3f, .25f, .16f}, .32f, .22f, 42);
        for (float s : sides) {
            float n = .5f * wall - .02f, f = hy - .06f - wall + .02f, w = f - n, l = 2 * (hx - .06f - wall + .02f);
            Mesh m = sheet("Mixed liquor", brew, water, int(l / .055f), int(w / .055f), false, [&](float u, float v) {
                float x = (u - .5f) * l, y = s > 0 ? lerpf(n, f, v) : -lerpf(f, n, v);
                Vec3 p{x, y, 0}, q = phase + p;
                float d = shaft(x, y);
                // Rotor discharge drives rolling cells that shear the froth into rafts.
                Vec3 roll{fbm(q * .55f, 3), fbm(q * .55f + Vec3(19), 3), 0};
                Vec2 cell = worley_noise(q * Vec3{.95f, 1.25f, 1} + roll * 1.9f);
                float raft = fbm(q * 1.15f + roll * 2.4f, 4), lace = 1 - smoothstep(.02f, .2f, cell.y - cell.x);
                float fizz = value_noise(q * 31), ring = std::exp(-square((d - 1.12f) / .42f)),
                      boil = smoothstep(2.5f, .9f, d);
                float spokes = .5f + .5f * gradient_noise({std::atan2(std::abs(y) - lane, x) * 5, d * 3.3f, phase.z});
                float bubble = 0;
                for (float r : drops())
                    bubble = std::max(bubble, smoothstep(.75f, .12f, std::hypot(x - r, std::abs(y) - spine - .42f)));
                float edge = smoothstep(.4f, 0, std::min({y * s - n, f - y * s, .5f * l - std::abs(x)}));
                float cover = saturate(.36f + 1.15f * raft + .4f * lace + .55f * ring * spokes + .35f * boil +
                                       .5f * bubble + .35f * edge - .2f);
                float foam = smoothstep(.42f, .66f, cover + .16f * (fizz - .5f));
                float chop = .5f * gradient_noise(q * Vec3{2.6f, 2.6f, 1}) + .32f * gradient_noise(q * 6.4f);
                p.z = level + .034f * chop * (1 + 2.6f * boil + 1.6f * bubble) + .15f * ring * spokes +
                      .07f * bubble * fizz + foam * (.012f + .022f * fizz);
                Vec3 dark = lerp(Vec3{.044f, .041f, .018f}, {.082f, .066f, .031f}, saturate(.5f + raft));
                Vec3 pale = lerp(Vec3{.17f, .135f, .076f}, {.45f, .405f, .3f},
                                 saturate(.2f + .55f * fizz + .6f * ring * spokes + .4f * bubble + .35f * raft));
                Vec3 c = lerp(dark, pale, foam);
                return Skin{p, {c, lerpf(.045f, .27f + .15f * c.x, foam)}, 0, 0};
            });
            m.face_materials.resize(m.triangle_count(), brew);
            m.face_parts.resize(m.triangle_count(), water);
            for (size_t i = 0; i < m.triangle_count(); ++i)
                if (m.vertex_albedo[m.indices[3 * i]].x > .13f) m.face_materials[i] = head, m.face_parts[i] = froth;
            shop.push_back(std::move(m));
        }
    }

    static float square(float x) { return x * x; }

    // Air drops keep clear of the aerator platforms.
    std::vector<float> drops() const {
        std::vector<float> x;
        for (int i = 0; i < int(hx / 1.05f); ++i) {
            float p = (i + .5f) * 2.1f - 1.05f * int(hx / 1.05f), near = 1e9f;
            for (int k = 0; k < count; ++k) near = std::min(near, std::abs(p - aerator(k)));
            if (near > 1.4f && std::abs(p) < hx - walk - .4f) x.push_back(p);
        }
        return x;
    }

    void aerators() {
        for (int i = 0; i < count; ++i)
            for (float s : sides) {
                float span = hy - walk - spine + .5f, half = 1.08f;
                Mat4 pose = at({aerator(i), s * lane, top});
                auto a = group("Platform steelwork", zinc, bridge).in(pose);
                for (float e : sides) {
                    a.box({e * (half - .06f), 0, .1f}, {.012f, span, .2f});
                    for (float z : {.006f, .194f}) a.box({e * (half - .06f), 0, z}, {.11f, span, .012f});
                    a.box({e * .42f, 0, .1f}, {.1f, span, .19f});
                }
                for (float y : {-.38f, -.13f, .13f, .38f}) a.box({0, y * span, .1f}, {2 * half - .14f, .07f, .16f});
                a.box({0, 0, .212f}, {1.05f, 1.15f, .02f}, .003f);
                for (float e : sides) grating(pose * at({e * .8f, 0, .214f}), .54f, span, alloy, bridge);
                for (float e : sides)
                    grating(pose * at({0, e * (.29f + .25f * span), .214f}), 1.06f, .5f * span - .58f, alloy, bridge);
                auto g = a.of(alloy).as(rail);
                for (float e : sides) g.guard({{e * half, -.5f * span, .21f}, {e * half, .5f * span, .21f}}, 1.3f);

                // Vertical motor on a helical reducer, shaft down to the cone.
                auto m = group("Aerator drive", drive, rotor).in(pose * at({0, 0, .222f}));
                m.turn({{.44f, 0},
                        {.44f, .05f},
                        {.37f, .07f},
                        {.33f, .32f},
                        {.4f, .34f},
                        {.4f, .4f},
                        {.29f, .43f},
                        {.25f, .56f},
                        {.3f, .57f},
                        {.3f, .61f},
                        {0, .61f}},
                       36);
                for (int k = 0; k < 8; ++k) {
                    Vec3 d = radial(kTwoPi * k / 8);
                    m.bar(d * .3f + Z * .05f, d * .42f + Z * .05f, .02f, .1f);
                    bolt(m.frame.transform_point(radial(kTwoPi * (k + .5f) / 8, .41f, .05f)), Z, .011f, rotor,
                         wear > .55f && k % 3 == 0);
                }
                m.box({.36f, 0, .2f}, {.16f, .3f, .2f}, .02f);
                m.in(at({0, 0, 1.03f}) * Mat4::rotation_y(kHalfPi)).motor(.235f, .72f, black);
                m.of(yellow).to(0, 0, .54f).hoop(.31f, .014f, 32, 6);
                m.of(steel).drum(.06f, .06f, level - top - .5f, 0, 16);
                auto cone = m.of(coated()).to(0, 0, level - top - .34f);
                cone.turn({{.12f, .3f}, {.3f, .2f}, {.92f, .1f}, {.92f, .07f}, {.12f, .1f}}, 40);
                for (int k = 0; k < 10; ++k) {
                    Vec3 d = radial(kTwoPi * k / 10);
                    cone.bar(d * .3f + Z * .06f, d * .95f + Z * .04f, .012f, .2f);
                }
                auto c = group("Local isolator", panel, rotor).in(pose * at({.83f, -s * .5f * span + s * .35f, .214f}));
                c.of(zinc).box({0, 0, .5f}, {.05f, .05f, 1});
                c.box({-.02f, 0, 1.06f}, {.17f, .3f, .4f}, .01f);
                c.of(orange).in(at({-.11f, 0, 1.08f}) * Mat4::rotation_y(-kHalfPi)).drum(.035f, .03f, 0, .03f, 14);
                c.of(black).pipe({{0, .03f, .86f},
                                  {0, .03f, .06f},
                                  {-.35f, s * .75f, .06f},
                                  {-.35f, s * .75f, .55f},
                                  {-.63f, s * .75f * .9f, .8f}},
                                 .014f, .07f, 8);
            }
    }
    MaterialId coated() {
        if (auto id = out.custom_materials.find_by_name("coal_tar_epoxy")) return id;
        return finish("coal_tar_epoxy", {.06f, .062f, .055f}, .08f, .5f, 0, .15f);
    }

    void airMain() {
        float r = .27f, end = hx + 1.15f, r2 = r * .74f, far = -hx + .75f;
        auto a = group("Air header", enamel, air);
        // Painted shell with rust breaking out at the weld seams and along the invert.
        auto main = [&](float x0, float x1, float rad) {
            shop.push_back(
                sheet("Air header shell", enamel, air, 48, std::max(4, int((x1 - x0) / .06f)), true,
                      [&, x0, x1, rad](float u, float v) {
                          float t = -kTwoPi * u, x = lerpf(x0, x1, v);
                          Vec3 p{x, rad * std::sin(t), header + rad * std::cos(t)}, q = phase + p;
                          float seam = crease(x - x0, 2.2f, .035f), low = smoothstep(.2f, -1, std::cos(t));
                          float chalk = smoothstep(-.2f, .9f, std::cos(t)) * (.5f + fbm(q * 1.4f, 3));
                          float rot = wear * smoothstep(.36f, .56f, fbm(q * 4.4f, 4) + .28f * seam + .16f * low);
                          float dirt = wear * smoothstep(.1f, .6f, gradient_noise(q * Vec3{6, 1.3f, 1.3f}) + .5f * low);
                          Vec3 c = lerp(Vec3{.13f, .27f, .33f}, {.25f, .36f, .4f}, saturate(.6f * wear * chalk)) *
                                   (1 + .1f * fbm(q * 7, 2));
                          c = lerp(lerp(c, {.09f, .1f, .085f}, .5f * dirt), {.18f, .075f, .028f}, rot);
                          p.y += .004f * seam * std::sin(t);
                          p.z += .004f * seam * std::cos(t);
                          return Skin{p, {c, lerpf(.34f, .19f, rot)}, .3f * rot};
                      }));
        };
        main(0, hx - .2f, r);
        main(far, -.42f, r2);
        auto along = [&](float x) { return at({x, 0, header}) * Mat4::rotation_y(kHalfPi); };
        a.in(along(-.42f)).turn({{r2, 0}, {r, .42f}}, 48);
        for (float x : {-.42f, 0.f}) a.in(along(x)).flange(x < 0 ? r2 : r, .022f, 12);
        a.in(along(far)).flange(r2, .024f, 12);
        a.in(along(far - .03f)).drum(0, r2 * 1.42f, -.004f, 0, 28);
        a.in(along(hx - .2f)).flange(r, .024f, 16);
        // Bellows take up thermal movement ahead of the drop to the blowers.
        std::vector<Vec2> bellow;
        for (int i = 0; i <= 36; ++i)
            bellow.push_back({r + .035f * (.5f - .5f * std::cos(kTwoPi * i / 6.f)), i * .4f / 36});
        a.of(stainless).in(along(hx - .17f)).turn(bellow, 44, true);
        a.in(along(hx + .25f)).flange(r, .024f, 16);
        a.pipe({{hx + .24f, 0, header}, {end, 0, header}, {end, 0, .95f}, {end + 1.55f, 0, .95f}}, r, .42f, 40);
        for (float s : sides)
            a.pipe({{end + 1.5f, 0, .95f}, {end + 1.5f, 1.45f * s, .95f}, {end + 2.0f, 1.45f * s, .95f}}, .17f, .26f,
                   28);

        auto saddles = group("Pipe saddles", zinc, air);
        for (int i = 0; i <= int(2 * hx / 2.75f); ++i) {
            float x = lerpf(far + .3f, hx - .55f, i / std::floor(2 * hx / 2.75f)), rad = x > -.1f ? r : r2;
            auto s = saddles.to(x, 0, 0);
            s.box({0, 0, top + .008f}, {.24f, .62f, .016f}, .002f);
            for (float e : sides) {
                s.box({0, .19f * e, .5f * (top + header - rad * .8f)}, {.08f, .08f, header - rad * .8f - top});
                bolt({x + .08f, .26f * e, top + .016f}, Z, .009f, air, wear > .6f);
            }
            s.in(at({0, 0, header}) * Mat4::rotation_y(kHalfPi))
                .turn({{rad + .012f, -.05f}, {rad + .012f, .05f}, {rad, .05f}}, 24, false, -.95f, .95f);
            s.box({0, 0, header - rad - .035f}, {.1f, .5f, .05f});
        }

        // Each drop leaves the crown of the main, throttles, and turns down over the lane.
        float d = .076f;
        auto v = group("Air drops", enamel, air);
        for (float x : drops())
            for (float s : sides) {
                float rad = x > 0 ? r : r2, reach = spine + .42f, rise = header + rad + .16f;
                v.pipe({{x, s * .1f, header + rad * .8f},
                        {x, s * .1f, rise},
                        {x, s * reach, rise},
                        {x, s * reach, level - .5f}},
                       d, .13f, 18);
                v.in(at({x, s * .1f, header + rad})).drum(d * 1.5f, d * 1.1f, -.03f, .05f, 20);
                Mat4 pose = at({x, s * .47f, rise}) * Mat4::rotation_z(s * kHalfPi);
                v.as(valves).of(drive).in(pose).valve(d, zinc);
                v.in(at({x, s * reach, top + .12f})).flange(d);
                auto h = saddles.to(x, s * (spine + .02f), top + .05f);
                h.bar({0, 0, 0}, {0, s * .5f, 0}, .05f, .05f);
                h.to(0, s * .4f, .02f).hoop(d + .008f, .012f, 20, 6);
            }
    }

    void blowers() {
        auto p = group("Blower pad", concrete, blower);
        float cx = hx + 4.35f;
        p.box({cx - .5f, 0, -.09f}, {4.2f, 5.2f, .34f}, .02f);
        for (float s : sides) {
            auto a = group("Blower enclosure", panel, blower).to(cx + .1f, 1.45f * s, .08f);
            a.of(steel).box({0, 0, .06f}, {2.06f, 1.5f, .12f}, .006f);
            a.box({0, 0, .92f}, {2, 1.44f, 1.6f}, .025f);
            a.box({0, 0, 1.745f}, {2.1f, 1.54f, .06f}, .015f);
            for (float x : {-.5f, .5f}) {
                for (float e : sides) {
                    a.of(black).box({x, e * .722f, .9f}, {.012f, .006f, 1.45f});
                    a.of(zinc).box({x + .38f, e * .735f, .95f}, {.03f, .03f, .16f}, .004f);
                }
            }
            for (int i = 0; i < 13; ++i) {
                a.in(at({1.006f, 0, .42f + .075f * i}) * Mat4::rotation_y(.6f)).box({}, {.05f, 1.1f, .006f});
                for (float e : sides)
                    a.in(at({-.03f, e * .73f, 1.1f + .04f * i}) * Mat4::rotation_x(-.6f * e))
                        .box({}, {.36f, .035f, .004f});
            }
            a.of(black).box({1.002f, 0, .87f}, {.006f, 1.12f, 1});
            auto silencer = a.of(enamel).to(.42f, 0, 1.77f);
            silencer.turn({{.19f, 0},
                           {.19f, .1f},
                           {.29f, .16f},
                           {.29f, .78f},
                           {.19f, .84f},
                           {.19f, .92f},
                           {.36f, .93f},
                           {.3f, 1.03f},
                           {0, 1.08f}},
                          36);
            for (float x : sides)
                for (float y : sides)
                    bolt(a.frame.transform_point({x * .97f, y * .78f, .02f}), Z, .012f, blower, false);
        }
        auto c = group("Control kiosk", panel, blower).to(cx + .85f, 0, .08f);
        c.box({0, 0, .92f}, {.5f, .95f, 1.65f}, .012f);
        c.of(zinc).box({.03f, 0, 1.77f}, {.66f, 1.08f, .03f}, .006f);
        c.of(black).box({.253f, 0, .95f}, {.006f, .01f, 1.5f});
    }

    void fittings() {
        auto a = group("Lights and lifebuoys", zinc, rail);
        for (float s : sides) {
            Vec3 p{-s * (hx - .5f), s * (hy - .16f), top};
            a.in(at(p)).drum(.062f, .042f, 0, 4.4f, 14);
            a.in(at(p)).box({0, 0, .01f}, {.24f, .24f, .02f}, .003f);
            a.pipe({p + Z * 4.38f, p + Z * 4.62f, p + Vec3{s * .15f, -s * .75f, 4.7f}}, .026f, .16f, 10);
            a.of(panel)
                .in(at(p + Vec3{s * .19f, -s * .95f, 4.7f}) * Mat4::rotation_z(s * .2f))
                .box({}, {.23f, .5f, .075f}, .025f);
            auto ring = a.of(orange).in(at({s * .32f * hx, s * (hy - .02f), top + .62f}) * Mat4::rotation_x(kHalfPi));
            ring.hoop(.29f, .055f, 40, 12);
            for (int i = 0; i < 4; ++i)
                ring.of(panel)
                    .in(Mat4::rotation_z(kHalfPi * i + .6f))
                    .to(.29f, 0, 0)
                    .box({}, {.12f, .07f, .118f}, .02f);
        }
        // Raw feed enters low on the west end.
        auto f = group("Influent main", drive, valves);
        f.pipe({{-hx + .1f, -.45f * hy, .42f}, {-hx - 1.25f, -.45f * hy, .42f}, {-hx - 1.25f, -.45f * hy, -.9f}}, .21f,
               .34f, 30);
        f.in(at({-hx - .3f, -.45f * hy, .42f}) * Mat4::rotation_y(kHalfPi)).flange(.21f, .026f, 12);
        f.to(-hx - .74f, -.45f * hy, .42f).valve(.165f, zinc);
    }

    void grounds_() {
        Vec2 half{hx + 13, hy + 13};
        float e = hx + 3.85f;
        auto outside = [=, this](float x, float y) {
            float tank = std::max(std::abs(x) - hx, std::abs(y) - hy),
                  pad_ = std::max(std::abs(x - e) - 2.1f, std::abs(y) - 2.6f);
            return Vec2{tank, pad_};
        };
        auto stone = [=](float x, float y) {
            Vec2 d = outside(x, y);
            return smoothstep(1.25f, .8f, std::min(d.x, d.y + .5f));
        };
        auto hole = [=](float x, float y) {
            Vec2 d = outside(x, y);
            return d.x < -.25f || d.y < -.25f;
        };
        grounds(grade, {1, 0}, half, .25f, stone, hole, flat);
        gravel(chips, {2, 0}, {hx + 5, hy + 1.6f}, 13000, .018f, [=](float x, float y) {
            Vec2 d = outside(x, y);
            return d.x < 0 || d.y < 0 ? 0 : std::max(stone(x, y), .03f);
        });
        turf(
            grass, {1, 0}, half, 12,
            [=](float x, float y) {
                Vec2 d = outside(x, y);
                return d.x < .1f || d.y < .1f ? 0 : 1 - .97f * stone(x, y);
            },
            flat);
        pad({1, 0, 0}, {half.x + 1, half.y + 1, 1}, 0, 4, B::MossLichen);
        dig({}, {hx - .22f, hy - .22f, 1}, level - 1.6f, 0, B::DampSoil);
        terrain(52, 34, 1.2f);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "aeration_treatment_basin";
    out.category = "structure.utility";
    Aeration a(out, seed, env, params);
    a.walls();
    a.walkways();
    a.guards();
    a.liquor();
    a.aerators();
    a.airMain();
    a.blowers();
    a.fittings();
    a.grounds_();
    a.close({{-a.hx - 1.6f, -a.hy, 0}, {a.hx + 5.4f, a.hy, a.top + 2}},
            2400 * (4 * a.hx + 6 * a.hy) * a.wall * 5 + 21000);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("aeration_treatment_basin", "structure.utility",
                    "Dual-lane activated sludge basin with surface aerators, concrete walkways and a blower air header",
                    generate)
