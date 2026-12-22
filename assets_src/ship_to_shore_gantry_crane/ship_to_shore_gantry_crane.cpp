#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace {
using namespace sierra;
using geom_ops::append_mesh;
using B = BuiltinMaterial;
using D = MicroDetailType;
using Poly = std::vector<Vec2>;
using Path = std::vector<Vec3>;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float ends[] = {-1.f, 1.f};

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }

// Drawing frame of a face: x to the viewer's right, y up, z outward.
Mat4 facing(Vec3 o, Vec3 n, Vec3 up = Z) { return Mat4::from_basis(cross(up, n), up, n, o); }

// Centred rolled section with its corner radius cut as a chamfer.
Poly rect(float w, float h, float c = 0) {
    float x = .5f * w, y = .5f * h;
    if (c <= 0) return {{-x, -y}, {x, -y}, {x, y}, {-x, y}};
    return {{c - x, -y}, {x - c, -y}, {x, c - y}, {x, y - c}, {x - c, y}, {c - x, y}, {-x, y - c}, {-x, c - y}};
}

// Parabolic hang between two anchors, denser than a B-spline needs.
Path sag(Vec3 a, Vec3 b, float drop, int n = 10) {
    Path p;
    for (int i = 0; i <= n; i++) {
        float t = float(i) / n;
        p.push_back(lerp(a, b, t) - Z * (4 * drop * t * (1 - t)));
    }
    return p;
}

// Stencil capitals on a 4 x 6 grid. Digit pairs are pen positions, spaces lift the pen.
const char *glyph(char c) {
    static const std::map<char, const char *> pen = {
        {'A', "0004264440 0242"}, {'B', "00063645443303 3342413000"}, {'C', "4536160501103041"},
        {'D', "00063645413000"}, {'E', "46060040 0333"}, {'F', "460600 0333"}, {'G', "4536160501103041 4323"},
        {'H', "0006 4046 0343"}, {'I', "2026"}, {'K', "0006 4602 1340"}, {'L', "060040"}, {'M', "0006234640"},
        {'N', "00064046"}, {'O', "100105163645413010"}, {'P', "00063645443303"}, {'R', "00063645443303 2340"},
        {'S', "453616050413334241301001"}, {'T', "0646 2620"}, {'U', "060110304146"}, {'V', "062046"},
        {'W', "0610243046"}, {'X', "0046 0640"}, {'Y', "0623 4623 2320"}, {'0', "100105163645413010"},
        {'1', "152620"}, {'2', "0516364544000040"}, {'3', "05163645443313 334241301001"}, {'4', "30360242"},
        {'5', "460603334241301001"}, {'6', "4536160501103041423303"}, {'7', "064610"},
        {'8', "13040516364544331302011030414233"}, {'9', "011030414536160504133344"}, {'-', "1333"}, {'.', "2021"}};
    auto it = pen.find(c);
    return it == pen.end() ? "" : it->second;
}

struct Rig {
    Mesh *mesh;
    PartId part;
    MaterialId mat;
    Mat4 frame{};
    float tint = 0;

    Rig in(const Mat4 &f) const { return {mesh, part, mat, frame * f, tint}; }
    Rig in(Vec3 p) const { return in(Mat4::translation(p)); }
    Rig of(MaterialId m) const { return {mesh, part, m, frame, tint}; }
    Rig as(PartId p) const { return {mesh, p, mat, frame, tint}; }
    Rig shade(float t) const { return {mesh, part, mat, frame, t}; }
    void add(const Mesh &m) const { append_mesh(*mesh, m, frame, tint); }
    void box(Vec3 c, Vec3 size, float bevel = 0) const {
        in(c).add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part));
    }
    // Convex section swept from a to b, optionally tapering. Stations along
    // the run keep baked occlusion local to the joints of a long member.
    void prism(const Poly &s, Vec3 a, Vec3 b, Vec3 up = Z, float pitch = 1.7f, Vec2 taper = {1, 1}) const {
        Vec3 d = normalize(b - a);
        if (std::abs(dot(d, up)) > .999f) up = std::abs(d.y) < .9f ? Y : X;
        Vec3 r = normalize(cross(up, d)), u = cross(d, r);
        int rows = std::max(1, int(std::ceil(length(b - a) / pitch)));
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        auto put = [&](Vec2 q, float t, Vec3 n) {
            q = {q.x * lerpf(1, taper.x, t), q.y * lerpf(1, taper.y, t)};
            m.positions.push_back(lerp(a, b, t) + r * q.x + u * q.y);
            m.normals.push_back(n);
            m.uvs.push_back({q.x + q.y, t});
        };
        for (size_t i = 0; i < s.size(); i++) {
            Vec2 p = s[i], q = s[(i + 1) % s.size()], e = q - p;
            Vec3 n = normalize(r * e.y - u * e.x);
            uint32_t k = m.positions.size();
            for (int j = 0; j <= rows; j++) {
                put(p, float(j) / rows, n);
                put(q, float(j) / rows, n);
                uint32_t c = k + 2 * j;
                if (j < rows) m.indices.insert(m.indices.end(), {c, c + 1, c + 3, c, c + 3, c + 2});
            }
        }
        for (int e = 0; e < 2; e++) {
            uint32_t k = m.positions.size();
            for (Vec2 q : s) put(q, e, d * (e ? 1.f : -1.f));
            for (uint32_t i = 2; i < s.size(); i++)
                m.indices.insert(m.indices.end(), {k, k + (e ? i - 1 : i), k + (e ? i : i - 1)});
        }
        add(m);
    }
    void beam(Vec3 a, Vec3 b, float w, float h, Vec3 up = Z) const {
        prism(rect(w, h, .08f * std::min(w, h)), a, b, up);
    }
    // Flat plate cut to a convex outline in the XY plane of the frame.
    void plate(const Poly &s, float t) const { prism(s, Z * (-.5f * t), Z * (.5f * t), Y); }
    void cone(Vec3 a, Vec3 b, float r0, float r1, int n = 16) const {
        auto f = Basis::from_normal(b - a);
        float l = length(b - a);
        in(Mat4::from_basis(f.tangent, f.bitangent, f.normal, a))
            .add(geom_ops::make_cylinder(r0, r1, l, n, std::max(1, int(l / 2.4f)), mat, part));
    }
    void tube(Vec3 a, Vec3 b, float r, int n = 8) const { cone(a, b, r, r, n); }
    // Welded I section with its web along up.
    void iron(Vec3 a, Vec3 b, float w, float h, Vec3 up = Z) const {
        Vec3 d = normalize(b - a), u = normalize(up - d * dot(up, d));
        float t = std::max(.012f, .06f * h);
        prism(rect(.6f * t, h - 2 * t), a, b, up);
        for (float s : ends) prism(rect(w, t), a + u * (s * .5f * (h - t)), b + u * (s * .5f * (h - t)), up);
    }
    // Plate box girder: overhanging flange edges and transverse diaphragm welds.
    void girder(Vec3 a, Vec3 b, float w, float h, Vec3 up = Z, float bay = 2.9f) const {
        Vec3 d = normalize(b - a), u = normalize(up - d * dot(up, d));
        prism(rect(w, h - .06f), a, b, up);
        for (float s : ends) prism(rect(w + .12f, .035f), a + u * (s * .5f * h), b + u * (s * .5f * h), up);
        float l = length(b - a);
        int n = std::max(1, int(l / bay));
        for (int i = 1; i < n; i++) {
            Vec3 c = lerp(a, b, float(i) / n);
            shade(tint - .3f).prism(rect(w + .022f, h - .07f), c - d * .022f, c + d * .022f, up);
        }
    }
    // Round bar or hose along a polyline with a transported frame.
    void pipe(const Path &p, float r, int n = 10) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        Vec3 side;
        float run = 0;
        for (size_t j = 0; j < p.size(); j++) {
            Vec3 d = normalize((j + 1 < p.size() ? normalize(p[j + 1] - p[j]) : Vec3{}) +
                               (j ? normalize(p[j] - p[j - 1]) : Vec3{}));
            side = j ? normalize(side - d * dot(side, d)) : Basis::from_normal(d).tangent;
            Vec3 over = cross(d, side);
            if (j) run += length(p[j] - p[j - 1]);
            for (int i = 0; i <= n; i++) {
                float a = kTwoPi * i / n;
                Vec3 o = side * std::cos(a) + over * std::sin(a);
                uint32_t k = m.positions.size(), q = k + n + 1;
                m.positions.push_back(p[j] + o * r);
                m.normals.push_back(o);
                m.uvs.push_back({a * r, run});
                if (i < n && j + 1 < p.size()) m.indices.insert(m.indices.end(), {k, k + 1, q + 1, k, q + 1, q});
            }
        }
        add(m);
    }
    // Turned profile in (radius, height) about Z. Rising runs face outward.
    void turn(const Poly &s, int n = 24, bool smooth = false) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        auto slope = [&](size_t j) {
            Vec2 d = s[j + 1] - s[j];
            return Vec2{d.y, -d.x} / std::max(1e-9f, length(d));
        };
        for (size_t j = 0; j + 1 < s.size(); j++) {
            Vec2 low = slope(j), high = low;
            if (smooth && j) low = low + slope(j - 1);
            if (smooth && j + 2 < s.size()) high = high + slope(j + 1);
            for (int e = 0; e < 2; e++)
                for (int i = 0; i <= n; i++) {
                    Vec2 q = s[j + e], w = e ? high : low;
                    float a = kTwoPi * i / n, c = std::cos(a), v = std::sin(a);
                    uint32_t k = m.positions.size(), t = k + n + 1;
                    m.positions.push_back({q.x * c, q.x * v, q.y});
                    m.normals.push_back(normalize(Vec3{w.x * c, w.x * v, w.y}));
                    m.uvs.push_back({a, q.y});
                    if (!e && i < n) m.indices.insert(m.indices.end(), {k, k + 1, t + 1, k, t + 1, t});
                }
        }
        add(m);
    }
    // Trapezoidal sheeting in the XY plane of the frame, flutes along Y, crests at z = 0.
    void sheet(float w, float h, float pitch, float depth, int rows = 2) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        int n = std::max(1, int(std::round(w / pitch)));
        float p = w / n;
        auto fold = [&](float u0, float u1, float d0, float d1) {
            Vec3 nrm = normalize(Vec3{d0 - d1, 0, u1 - u0});
            uint32_t k = m.positions.size();
            for (int j = 0; j <= rows; j++) {
                float v = h * (float(j) / rows - .5f);
                for (int e = 0; e < 2; e++) {
                    m.positions.push_back({e ? u1 : u0, v, e ? d1 : d0});
                    m.normals.push_back(nrm);
                    m.uvs.push_back({e ? u1 : u0, v});
                }
                uint32_t c = k + 2 * j;
                if (j < rows) m.indices.insert(m.indices.end(), {c, c + 1, c + 3, c, c + 3, c + 2});
            }
        };
        for (int i = 0; i < n; i++) {
            float u = i * p - .5f * w;
            fold(u, u + .13f * p, 0, 0);
            fold(u + .13f * p, u + .37f * p, 0, -depth);
            fold(u + .37f * p, u + .63f * p, -depth, -depth);
            fold(u + .63f * p, u + .87f * p, -depth, 0);
            fold(u + .87f * p, u + p, 0, 0);
        }
        add(m);
    }
    // Painted marking: a one-sided convex outline in the XY plane of the frame.
    void flat(const Poly &s) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        for (uint32_t i = 0; i < s.size(); i++) {
            m.positions.push_back({s[i].x, s[i].y, 0});
            m.normals.push_back(Z);
            m.uvs.push_back(s[i]);
            if (i > 1) m.indices.insert(m.indices.end(), {0u, i - 1, i});
        }
        add(m);
    }
    // Stencilled lettering centred on the frame origin.
    void print(const std::string &text, float h) const {
        float g = h / 6.9f, w = .9f * g, pen = -.5f * (6.2f * g * text.size() - 2.2f * g);
        for (char c : text) {
            std::string p;
            std::vector<std::string> runs{""};
            for (const char *k = glyph(c); *k; ++k)
                *k == ' ' ? runs.push_back("") : runs.back().push_back(*k);
            for (auto &run : runs)
                for (size_t i = 0; i + 3 < run.size(); i += 2) {
                    Vec2 a{pen + (run[i] - '0') * g, (run[i + 1] - '3') * g};
                    Vec2 b{pen + (run[i + 2] - '0') * g, (run[i + 3] - '3') * g};
                    Vec2 d = (b - a) / std::max(1e-6f, length(b - a)), n{-d.y * .5f * w, d.x * .5f * w};
                    a = a - d * (.42f * w), b = b + d * (.42f * w);
                    flat({a - n, b - n, b + n, a + n});
                }
            pen += 6.2f * g;
        }
    }
    // Tubular guardrail standing on a path, with knee rail and toe board.
    void rail(const Path &p, float h = 1.1f, float gap = 1.6f, float r = .022f) const {
        for (size_t i = 0; i + 1 < p.size(); i++) {
            Vec3 a = p[i], b = p[i + 1];
            int n = std::max(1, int(std::ceil(length(b - a) / gap)));
            for (int k = i ? 1 : 0; k <= n; k++) {
                Vec3 q = lerp(a, b, float(k) / n);
                tube(q, q + Z * h, r, 6);
            }
            tube(a + Z * h, b + Z * h, r, 6);
            tube(a + Z * (.55f * h), b + Z * (.55f * h), .8f * r, 6);
            if (std::abs(a.z - b.z) < .05f) prism(rect(.008f, .12f), a + Z * .06f, b + Z * .06f);
        }
    }
    // Grated walkway on edge channels. The mask adds rails to the left (1) or right (2) of travel.
    void walk(Vec3 a, Vec3 b, float w, MaterialId grate, int mask = 3) const {
        Vec3 d = normalize(b - a), l = normalize(cross(Z, d));
        of(grate).prism(rect(w, .035f), a - Z * .02f, b - Z * .02f);
        for (float s : ends) {
            Vec3 o = l * (s * .5f * w);
            prism(rect(.05f, .14f), a + o - Z * .06f, b + o - Z * .06f);
            if (mask & (s > 0 ? 1 : 2)) rail({a + o, b + o});
        }
    }
    void stair(Vec3 a, Vec3 b, float w, MaterialId grate, bool rails = true) const {
        Vec3 h = b - a;
        h.z = 0;
        Vec3 d = normalize(h), l = cross(Z, d);
        int n = std::max(2, int(std::round((b.z - a.z) / .2f)));
        for (int i = 1; i < n; i++) of(grate).in(Mat4::from_basis(d, l, Z, lerp(a, b, float(i) / n))).box({}, {.27f, w, .035f});
        for (float s : ends) {
            Vec3 o = l * (s * .5f * w);
            prism(rect(.045f, .22f), a + o, b + o);
            if (rails) rail({a + o, b + o}, 1.05f, 1.5f);
        }
    }
    // Switchback stair with end landings. d is the run, o points to the outer lane.
    void flights(Vec3 p, Vec3 d, Vec3 o, float w, float run, float rise, int n, MaterialId grate) const {
        for (int i = 0; i < n; i++) {
            bool back = i % 2;
            Vec3 lane = p + o * (back ? w + .08f : 0) + Z * (i * rise);
            Vec3 s = lane + d * (back ? run : 0), e = lane + d * (back ? 0 : run) + Z * rise;
            stair(s, e, w, grate);
            float dir = back ? -1 : 1;
            Vec3 c = p + o * (.5f * w + .04f) + d * ((back ? 0 : run) + dir * .5f) + Z * ((i + 1) * rise);
            float x = w + .54f;
            of(grate).in(Mat4::from_basis(d, o, cross(d, o), c)).box({}, {1.f, 2 * x, .04f});
            Vec3 u = d * (dir * .5f), v = o * x;
            rail({c - u - v, c + u - v, c + u + v, c - u + v});
        }
    }
    // Rung ladder rising from p. n points away from the wall; hoops start at 2.3 m.
    void ladder(Vec3 p, Vec3 n, float h, bool cage = true) const {
        Vec3 l = cross(Z, n);
        for (float s : ends) prism(rect(.06f, .014f), p + l * (s * .22f), p + l * (s * .22f) + Z * (h + 1), n);
        for (float z = .25f; z < h; z += .3f) tube(p - l * .22f + Z * z, p + l * .22f + Z * z, .011f, 5);
        if (!cage || h < 3.2f) return;
        auto hoop = [&](float a) { return p + l * (.36f * std::cos(a)) + n * (.36f + .36f * std::sin(a)); };
        for (float z = 2.3f; z < h + 1; z += .9f) {
            Path q{p - l * .22f + Z * z};
            for (int i = 8; i >= 0; i--) q.push_back(hoop(-.45f + (kPi + .9f) * i / 8) + Z * z);
            q.push_back(p + l * .22f + Z * z);
            pipe(q, .012f, 4);
        }
        for (int i = 1; i < 6; i++) {
            Vec3 q = hoop(kPi * i / 6);
            tube(q + Z * 2.3f, q + Z * (h + 1), .009f, 4);
        }
    }
    // Rust breaking through the paint, with a stain running down the frame's -Y.
    void scab(Rng &r, float size, float run) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        constexpr int n = 13;
        float phase = r.range(0, 99);
        m.positions.push_back({});
        for (int i = 0; i < n; i++) {
            float a = kTwoPi * i / n, c = std::cos(a), s = std::sin(a);
            float q = size * (.62f + .75f * gradient_noise({2.1f * c + phase, 2.1f * s, phase}));
            m.positions.push_back({q * c, q * s * .7f - (s < -.7f ? run * r.uniform() : 0), 0});
            m.indices.insert(m.indices.end(), {0u, uint32_t(i + 1), uint32_t((i + 1) % n + 1)});
        }
        m.normals.assign(m.positions.size(), Z);
        add(m);
    }
};

// Two-pack coating over primed plate. Chalking is folded into the reflectance.
MaterialId paint(AssetGeometry &a, const char *name, Vec3 rgb, float nir, float rough = .46f, float coat = .12f) {
    auto m = a.custom_materials.get(mat_id(B::GalvanizedSteel));
    m.name = name;
    m.mat_class = MaterialClass::OpaqueDielectric;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.metallic = 0;
    m.anisotropy = 0;
    m.roughness = rough;
    m.coat_weight = coat;
    m.coat_roughness = .3f;
    m.bump_strength = .03f;
    m.weathering_tint = {.105f, .07f, .046f};
    m.thermal_emissivity = .91f;
    return a.custom_materials.register_material(m);
}

MaterialId metal(AssetGeometry &a, const char *name, Vec3 rgb, float nir, float rough, float metallic) {
    auto m = a.custom_materials.get(mat_id(B::GalvanizedSteel));
    m.name = name;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.roughness = rough;
    m.metallic = metallic;
    m.weathering_tint = {.12f, .075f, .045f};
    return a.custom_materials.register_material(m);
}

// Dielectric without pattern: rubber, plastics, road paint.
MaterialId plain(AssetGeometry &a, const char *name, Vec3 rgb, float nir, float rough, D detail = D::None) {
    auto m = a.custom_materials.get(mat_id(B::AsphaltWeathered));
    m.name = name;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.roughness = rough;
    m.micro_detail = detail;
    m.weathering_tint = {.085f, .074f, .06f};
    return a.custom_materials.register_material(m);
}

// Trafficked paving keeps its pores scoured, so it borrows the aggregate and
// crack field of asphalt instead of the mossy cast-concrete response.
MaterialId pavement(AssetGeometry &a, const char *name, Vec3 rgb, float nir) {
    auto m = a.custom_materials.get(mat_id(B::AsphaltWeathered));
    m.name = name;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.bump_strength = .15f;
    m.roughness = .82f;
    m.weathering_tint = rgb * .38f;
    return a.custom_materials.register_material(m);
}

// Streaks gather on steep plate, chalk and dust on ledges. The renderer turns
// the drip channel into vertical runs in world space.
void weather(AssetGeometry &a, Seed seed, float amount) {
    Vec3 o = Rng(seed).unit_sphere() * 40;
    auto coat = [&](Mesh &m) {
        for (size_t i = 0; i < m.positions.size(); i++) {
            auto &t = m.attrs[i];
            float blotch = fbm(o + m.positions[i] * .43f, 3), steep = 1 - std::abs(m.normals[i].z);
            t.wear = saturate(t.wear + amount * (.24f + .55f * blotch));
            t.drip_factor = saturate(amount * steep * (.62f + 1.1f * blotch));
            t.color_jitter = clampf(t.color_jitter + .3f * blotch, -1, 1);
        }
    };
    for (auto &m : a.meshes) geom_ops::ensure_attrs(m), coat(m);
    for (auto &p : a.prototypes)
        for (auto &m : p.meshes) geom_ops::ensure_attrs(m), coat(m);
}

struct Livery {
    MaterialId skin, ink;
    std::string line, code;
};

// ISO 1AAA dry box: bottom centre at the frame origin, long axis X, doors at +X.
void box40(Rig r, const Livery &v, MaterialId steel, MaterialId dark, float len = 12.192f, float high = 2.896f) {
    constexpr float w = 2.438f;
    float x = .5f * len, y = .5f * w;
    r = r.of(v.skin);
    for (float s : ends) {
        for (float t : ends) {
            r.prism(rect(.13f, .15f), {s * (x - .075f), t * (y - .065f), .1f}, {s * (x - .075f), t * (y - .065f), high - .1f});
            for (float z : {.059f, high - .059f}) {
                Vec3 c{s * (x - .089f), t * (y - .081f), z};
                r.shade(-.25f).box(c, {.178f, .162f, .118f}, .008f);
                r.of(dark).box(c + X * (s * .06f), {.0615f, .07f, .06f});
                r.of(dark).box(c + Y * (t * .05f), {.08f, .0635f, .055f});
                r.of(dark).box(c + Z * (z > 1 ? .03f : -.03f), {.11f, .06f, .0605f});
            }
        }
        r.prism(rect(.06f, .15f), {-x + .1f, s * (y - .035f), .1f}, {x - .1f, s * (y - .035f), .1f});
        r.prism(rect(.06f, .07f), {-x + .1f, s * (y - .035f), high - .05f}, {x - .1f, s * (y - .035f), high - .05f});
        r.prism(rect(.1f, .13f), {s * (x - .06f), -y + .1f, .09f}, {s * (x - .06f), y - .1f, .09f});
        r.prism(rect(.1f, .11f), {s * (x - .06f), -y + .1f, high - .07f}, {s * (x - .06f), y - .1f, high - .07f});
        r.in(facing({0, s * (y - .012f), .5f * high + .03f}, Y * s)).sheet(len - .3f, high - .28f, .278f, .036f, 3);
        // Panel print rides on the crests, clear of the corrugation.
        auto art = r.of(v.ink).in(facing({0, s * (y - .008f), 0}, Y * s));
        art.in(Vec3{-.12f * len, .57f * high, 0}).print(v.line, .72f);
        art.in(Vec3{x - 1.75f, high - .5f, 0}).print(v.code, .19f);
        art.in(Vec3{x - 1.45f, high - .82f, 0}).print("45G1", .16f);
    }
    r.in(facing({-x + .03f, 0, .5f * high}, -X)).sheet(w - .28f, high - .26f, .25f, .045f, 2);
    r.in(Mat4::from_basis(Y, -X, Z, {0, 0, high - .006f})).sheet(w - .1f, len - .24f, 2.4f, .001f, 5);
    r.in(facing({0, 0, high - .004f}, Z, Y)).sheet(len - .5f, w - .3f, .209f, .02f, 2);
    r.of(dark).box({0, 0, .16f}, {len - .25f, w - .14f, .05f});
    for (float u = -x + .6f; u < x - .4f; u += .61f) r.shade(-.3f).box({u, 0, .09f}, {.045f, w - .14f, .12f});
    auto door = r.in(facing({x - .03f, 0, .5f * high + .01f}, X));
    for (float s : ends) {
        door.box({s * .57f, 0, 0}, {1.1f, high - .3f, .045f}, .01f);
        for (float q : {-.93f, -.31f, .31f, .93f}) door.box({s * .57f, q * .38f * high, .03f}, {1.f, .3f, .02f}, .009f);
        for (float q : {.2f, .86f}) {
            float u = s * q;
            door.of(steel).tube({u, -.5f * high + .12f, .068f}, {u, .5f * high - .14f, .068f}, .017f, 8);
            for (float z : {-.4f, -.14f, .14f, .4f}) door.of(steel).box({u, z * high, .06f}, {.1f, .05f, .05f}, .004f);
            door.of(steel).box({u + s * .16f, -.13f * high, .08f}, {.4f, .035f, .016f}, .003f);
        }
        for (float z : {-.38f, -.13f, .13f, .38f}) door.box({s * 1.12f, z * high, .025f}, {.09f, .13f, .06f}, .006f);
    }
    door.of(dark).box({0, 0, .02f}, {.022f, high - .3f, .012f});
    door.of(v.ink).in(Vec3{.52f, .36f * high, .028f}).print(v.code, .1f);
}

std::vector<Livery> liveries(AssetGeometry &a) {
    auto ink = plain(a, "container_ink", {.56f, .55f, .5f}, .58f, .6f);
    auto dark = plain(a, "container_ink_dark", {.03f, .03f, .032f}, .05f, .6f);
    return {{paint(a, "box_oxblood", {.15f, .024f, .017f}, .25f, .56f, .05f), ink, "HARLOW", "HRLU 412093 5"},
            {paint(a, "box_navy", {.014f, .034f, .088f}, .08f, .54f, .05f), ink, "TIDEWAY", "TDWU 730518 2"},
            {paint(a, "box_ochre", {.36f, .125f, .016f}, .42f, .56f, .05f), ink, "HALDEN", "HLDU 266140 8"},
            {paint(a, "box_forest", {.018f, .078f, .043f}, .16f, .56f, .05f), ink, "NORDFELL", "NDFU 905827 1"},
            {paint(a, "box_grey", {.33f, .335f, .33f}, .36f, .58f, .05f), dark, "VESPER", "VSPU 158306 4"},
            {paint(a, "box_teal", {.022f, .13f, .16f}, .18f, .55f, .05f), ink, "PELAGIC", "PLGU 640271 9"}};
}

// Telescopic spreader hanging from its headblock, resting on z = 0 with twistlocks engaged.
void spreader(Rig r, MaterialId frame, MaterialId steel, MaterialId rubber, float len = 12.192f, bool roped = true) {
    r = r.of(frame);
    float x = .5f * len - .089f;
    r.box({0, 0, .42f}, {5.4f, 1.5f, .5f}, .03f);
    r.shade(-.35f).box({0, 0, .46f}, {4.6f, 1.62f, .28f}, .02f);
    for (float s : ends) {
        for (float t : ends) {
            r.prism(rect(.26f, .32f, .02f), {s * 1.1f, t * .48f, .36f}, {s * (x - .1f), t * .48f, .36f});
            r.of(steel).tube({s * 2.7f, t * .2f, .5f}, {s * (x - .3f), t * .2f, .5f}, .045f, 8);
            r.box({s * x, t * 1.12f, .17f}, {.3f, .26f, .3f}, .02f);
            r.of(steel).tube({s * x, t * 1.137f, -.09f}, {s * x, t * 1.137f, .5f}, .032f, 10);
            // Corner flippers folded down around the casting.
            auto g = r.in(Vec3{s * (x + .16f), t * 1.28f, .14f});
            g.prism(rect(.05f, .3f), {}, {s * .03f, t * .02f, -.42f}, X);
            g.of(steel).box({-s * .02f, -t * .05f, .06f}, {.2f, .16f, .14f}, .02f);
        }
        r.prism(rect(.36f, .34f, .03f), {s * x, -1.05f, .33f}, {s * x, 1.05f, .33f});
        r.of(rubber).box({s * (x + .2f), 0, .33f}, {.06f, 1.4f, .16f}, .02f);
        r.of(steel).box({s * 1.9f, 0, .78f}, {.8f, .6f, .28f}, .02f);
    }
    if (!roped) return;
    // Headblock with rope sheaves and the cable basket.
    r.box({0, 0, 1.12f}, {3.9f, .8f, .42f}, .03f);
    for (float s : ends) {
        r.box({s * 1.5f, 0, .84f}, {.24f, .5f, .4f}, .02f);
        for (float t : ends) {
            r.of(steel).tube({s * 1.55f - .06f, t * .52f, 1.5f}, {s * 1.55f + .06f, t * .52f, 1.5f}, .36f, 20);
            r.prism(rect(.05f, .3f), {s * 1.55f - .1f, t * .52f, 1.2f}, {s * 1.55f - .1f, t * .52f, 1.72f}, X);
            r.prism(rect(.05f, .3f), {s * 1.55f + .1f, t * .52f, 1.2f}, {s * 1.55f + .1f, t * .52f, 1.72f}, X);
        }
        r.prism(rect(.16f, .1f), {s * 1.55f, -.6f, 1.36f}, {s * 1.55f, .6f, 1.36f});
    }
    r.of(steel).cone({0, 0, 1.33f}, {0, 0, 1.8f}, .4f, .52f, 18);
}

// Suspended crane cab hanging below z = 0, windscreen toward +Y, sloped floor glazing.
void cabin(Rig r, MaterialId shell, MaterialId dark, MaterialId glass, Vec3 half = {1.05f, 1.35f, 1.15f}) {
    r = r.of(shell);
    float x = half.x, y = half.y, h = 2 * half.z;
    r.box({0, -.05f, -.09f}, {2 * x + .2f, 2 * y + .3f, .18f}, .03f);
    r.box({0, -.35f * y, -h - .06f}, {2 * x, 1.3f * y, .14f}, .02f);
    r.box({0, -y + .04f, -.5f * h}, {2 * x, .09f, h}, .01f);
    r.of(dark).box({0, -y + .1f, -.5f * h}, {2 * x - .1f, .03f, h - .1f});
    for (float s : ends) {
        r.beam({s * x, -y, -.1f}, {s * x, -y, -h}, .1f, .1f);
        r.beam({s * x, y, -.1f}, {s * x, y, -.62f * h}, .08f, .08f);
        r.beam({s * x, y, -.62f * h}, {s * x, .3f * y, -h}, .08f, .08f);
        r.beam({s * x, -.15f * y, -.1f}, {s * x, -.15f * y, -h}, .07f, .07f);
        r.beam({s * x, -y, -.62f * h}, {s * x, y, -.62f * h}, .07f, .07f);
        r.box({s * x, -.57f * y, -.81f * h}, {.05f, .84f * y, .36f * h});
        r.of(glass).box({s * (x - .01f), 0, -.35f * h}, {.012f, 2 * y - .1f, .52f * h});
        r.of(glass).box({s * (x - .01f), .08f * y, -.8f * h}, {.012f, .42f * y, .34f * h});
    }
    r.beam({-x, y, -.62f * h}, {x, y, -.62f * h}, .08f, .08f);
    r.beam({-x, .3f * y, -h}, {x, .3f * y, -h}, .08f, .08f);
    r.of(glass).box({0, y - .01f, -.36f * h}, {2 * x - .1f, .012f, .52f * h});
    r.of(glass).prism(rect(2 * x - .1f, .012f), {0, y, -.62f * h}, {0, .3f * y, -h}, Vec3{0, 1, -1});
    auto seat = r.of(dark);
    seat.box({0, -.25f * y, -.8f * h}, {.5f, .5f, .14f}, .03f);
    seat.box({0, -.44f * y, -.55f * h}, {.48f, .12f, .7f}, .03f);
    seat.box({0, -.25f * y, -.9f * h}, {.2f, .2f, .3f});
    for (float s : ends) seat.box({s * .42f, .02f, -.7f * h}, {.2f, .6f, .16f}, .02f);
}

// Cone fender pair behind a rubbing panel, hung from the cope (z = 0), facing +Y.
void fender(Rig p, MaterialId rust, MaterialId chain) {
    p.box({0, .82f, -1.75f}, {2.1f, .1f, 3.5f}, .04f);
    for (float s : ends)
        for (float z : {-.75f, -2.6f}) {
            p.in(Mat4::translation({s * .5f, 0, z}) * Mat4::rotation_x(-kHalfPi))
                .turn({{.44f, 0}, {.44f, .08f}, {.25f, .3f}, {.33f, .6f}, {.36f, .78f}, {0, .78f}}, 18, true);
            p.of(chain).tube({s * .95f, .02f, z + .5f}, {s * .95f, .78f, z - .1f}, .035f, 6);
        }
    for (float z : {-.6f, -1.75f, -2.9f})
        for (float x : {-.7f, 0.f, .7f}) p.of(rust).tube({x, .86f, z}, {x, .885f, z}, .05f, 8);
}

void bollard(Rig p, MaterialId rust) {
    p.of(rust).box({0, 0, .03f}, {.9f, .8f, .1f}, .02f);
    p.turn({{.3f, .05f}, {.21f, .18f}, {.19f, .42f}, {.27f, .52f}, {.28f, .6f}, {.2f, .68f}, {0, .7f}}, 20, true);
    p.beam({-.48f, .04f, .55f}, {.48f, .04f, .55f}, .2f, .17f);
}

// Yard tractor under a 40 ft skeletal chassis, heading +X. A box sits on z = 1.42.
void tractor(Rig p, MaterialId red, MaterialId black, MaterialId dark, MaterialId grate, MaterialId amber) {
    for (float s : ends) p.of(red).iron({-6.3f, s * .5f, 1.2f}, {6.f, s * .5f, 1.2f}, .16f, .32f);
    for (float x : {-6.1f, -2.f, 2.f, 5.9f}) p.of(red).box({x, 0, 1.3f}, {.26f, 2.44f, .22f}, .02f);
    // Rear ICC underride bumper, light bar, tail lamps, reflectors and mudflaps.
    p.of(red).box({-6.34f, 0, .58f}, {.10f, 2.38f, .14f}, .015f);
    for (float s : ends) {
        p.of(red).box({-6.30f, s * .72f, .88f}, {.10f, .10f, .54f}, .01f);
        p.of(dark).box({-6.35f, s * .92f, 1.28f}, {.04f, .44f, .14f}, .01f);
        p.of(red).box({-6.38f, s * 1.00f, 1.28f}, {.03f, .14f, .09f}, .008f);
        p.of(amber).box({-6.38f, s * .79f, 1.28f}, {.03f, .10f, .08f}, .008f);
        p.of(black).box({-6.28f, s * .94f, .52f}, {.025f, .58f, .64f}, .005f);
    }
    for (float s : ends) p.of(red).box({3.3f, s * .5f, .55f}, {.14f, .14f, 1.05f}, .01f);
    p.of(dark).box({7.2f, 0, .78f}, {5.4f, .9f, .32f}, .03f);
    p.box({9.05f, .1f, 1.18f}, {1.7f, 2.2f, .75f}, .1f);
    p.of(amber).box({9.95f, 0, .7f}, {.18f, 2.4f, .32f}, .04f);
    p.box({8.05f, .5f, 1.95f}, {1.5f, 1.3f, 2.2f}, .1f);
    for (float s : ends) {
        p.of(dark).box({8.05f, .5f + s * .645f, 2.4f}, {1.1f, .03f, .85f}, .01f);
        p.of(dark).box({8.05f + s * .745f, .5f, 2.4f}, {.03f, 1.05f, .85f}, .01f);
    }
    p.of(amber).cone({8.05f, .5f, 3.05f}, {8.05f, .5f, 3.22f}, .09f, .07f, 10);
    p.of(grate).tube({7.f, -.75f, 1.f}, {7.f, -.75f, 2.9f}, .07f, 10);
    auto wheel = [&](float x, float y) {
        auto w = p.of(black).in(at(x, y, .505f) * Mat4::rotation_x(-kHalfPi));
        w.turn({{.28f, -.12f}, {.46f, -.145f}, {.51f, -.1f}, {.51f, .1f}, {.46f, .145f}, {.28f, .12f}}, 26, true);
        w.of(p.mat).turn({{0, -.07f}, {.28f, -.11f}}, 16);
        w.of(p.mat).turn({{.28f, .11f}, {0, .07f}}, 16);
    };
    for (float s : ends) {
        wheel(9.f, s * 1.05f);
        for (float x : {6.4f, -4.4f, -5.65f})
            for (float y : {1.1f, .76f}) wheel(x, s * y);
    }
}

// Quay deck is z = 0. X runs along the berth and Y seaward from the waterside rail.
constexpr float gauge = 30.5f, face = 3.5f, tide = -2.6f, legX = 9.2f, half = 34;
constexpr float girderZ = 31.5f, girderX = 3.2f, hinge = 3.4f, crown = 34.f;

struct Crane {
    AssetGeometry &out;
    Seed seed;
    const EnvState &env;
    float reach, back, wear, trolley, hoist, sway;

    PartId quay = out.register_part("Quay wall and apron", "infrastructure.quay");
    PartId rails = out.register_part("Crane rails", "infrastructure.rail");
    PartId berth = out.register_part("Fenders and bollards", "infrastructure.mooring");
    PartId marks = out.register_part("Apron markings", "ground.marking");
    PartId gear = out.register_part("Gantry bogies", "crane.bogie");
    PartId portal = out.register_part("Portal frame", "crane.structure");
    PartId boom = out.register_part("Boom and backreach girders", "crane.boom");
    PartId apex = out.register_part("Apex frame and stays", "crane.structure");
    PartId house = out.register_part("Machinery house", "crane.machinery");
    PartId access = out.register_part("Stairs, walkways and rails", "crane.access");
    PartId cab = out.register_part("Trolley and operator cab", "crane.trolley");
    PartId lift = out.register_part("Spreader and headblock", "crane.spreader");
    PartId cargo = out.register_part("ISO containers", "cargo.container");
    PartId trucks = out.register_part("Terminal tractor and chassis", "vehicle.truck");
    PartId ropes = out.register_part("Wire ropes", "crane.rope");

    MaterialId blue{}, white{}, yellow{}, red{}, grate{}, steel{}, rope{}, black{}, dark{}, rust{}, glass{}, lens{}, apron{}, asphalt{}, cope{}, line{}, amber{};
    std::vector<Livery> boxes{};

    void materials(bool redScheme) {
        blue = redScheme ? paint(out, "crane_red", {.3f, .03f, .02f}, .36f) : paint(out, "crane_blue", {.013f, .068f, .2f}, .13f);
        white = paint(out, "crane_white", {.56f, .565f, .545f}, .6f);
        yellow = paint(out, "spreader_yellow", {.6f, .32f, .018f}, .56f);
        red = paint(out, "aviation_red", {.42f, .035f, .02f}, .44f);
        grate = metal(out, "galvanised_grating", {.2f, .212f, .22f}, .19f, .56f, .6f);
        steel = metal(out, "polished_running_steel", {.33f, .32f, .31f}, .33f, .3f, .92f);
        rope = metal(out, "greased_wire_rope", {.045f, .043f, .04f}, .06f, .5f, .5f);
        black = plain(out, "bogie_rubber", {.018f, .018f, .018f}, .03f, .8f);
        dark = mat_id(B::DarkInterior);
        rust = mat_id(B::RustedSteel);
        glass = mat_id(B::ArchitecturalGlass);
        lens = metal(out, "floodlight_lens", {.62f, .63f, .62f}, .6f, .2f, .4f);
        apron = pavement(out, "quay_apron_concrete", {.235f, .22f, .19f}, .27f);
        asphalt = mat_id(B::AsphaltWeathered);
        cope = pavement(out, "marine_caisson_concrete", {.19f, .178f, .15f}, .22f);
        line = plain(out, "road_paint", {.52f, .51f, .47f}, .55f, .7f);
        amber = plain(out, "edge_paint", {.52f, .3f, .03f}, .5f, .7f);
        boxes = liveries(out);
    }

    Rig make(const char *name, PartId part, MaterialId mat, Mat4 f = {}) {
        auto &m = out.meshes.emplace_back();
        m.name = name;
        m.default_material = mat;
        m.default_part = part;
        return {&m, part, mat, f};
    }
    uint32_t proto(const char *name, PartId part, MaterialId mat, auto build) {
        Prototype p;
        p.name = name;
        p.meshes.emplace_back().name = name;
        build(Rig{&p.meshes[0], part, mat});
        return out.add_prototype(std::move(p));
    }
    void place(uint32_t id, const std::vector<Mat4> &xf) {
        InstanceGroup g;
        g.prototype_index = id;
        for (auto &m : xf) g.add(m, {.instance_id = uint32_t(g.count() + 1)});
        out.instances.push_back(std::move(g));
    }

    void wharf() {
        auto r = make("Caisson quay", quay, cope);
        for (int i = 0; i < 4; i++) {
            float x = -half + 17.f * i + 8.5f;
            Rng g(seed.child("caisson", i));
            r.shade(g.range(-.35f, .3f)).box({x, face - 1.75f, -3.4f}, {16.96f, 3.5f, 6.7f}, .03f);
            r.of(apron).shade(g.range(-.25f, .25f)).box({x, face - 5.6f, -.3f}, {16.97f, 11.2f, .6f}, .012f);
        }
        // Cope angle and yellow edge line; the terrain takes over behind the apron.
        r.of(amber).as(marks).box({0, face - .16f, .08f}, {2 * half, .26f, .17f}, .02f);
        for (float y : {0.f, -gauge}) {
            if (y < 0) r.of(apron).shade(-.12f).box({0, y, -.24f}, {2 * half, 2.3f, .5f}, .01f);
            r.of(dark).box({0, y, .002f}, {2 * half, .3f, .012f});
            auto t = r.as(rails);
            t.of(rust).box({0, y, -.04f}, {2 * half, .19f, .1f}, .004f);
            t.of(steel).box({0, y, .012f}, {2 * half, .098f, .055f}, .006f);
        }
        // Cable slot with its rubber belt cover, beside the waterside rail.
        r.of(dark).box({0, 1.5f, .003f}, {2 * half, .16f, .012f});
        r.of(black).box({0, 1.5f, .007f}, {2 * half, .1f, .014f});
        for (int i = 0; i < 12; i++) {
            float x = -half + 5.67f * i + 2.8f;
            r.of(rust).box({x, 2.32f, .008f}, {.9f, .7f, .014f});
        }
        place(proto("Panel fender", berth, black, [&](Rig p) { fender(p, rust, rope); }),
              {at(-27.2f, face, 0), at(-13.6f, face, 0), at(0, face, 0), at(13.6f, face, 0), at(27.2f, face, 0)});
        place(proto("Tee bollard", berth, amber, [&](Rig p) { bollard(p, rust); }),
              {at(-20.4f, 2.7f, 0), at(-6.8f, 2.7f, 0), at(6.8f, 2.7f, 0), at(20.4f, 2.7f, 0)});
        auto m = make("Lane paint", marks, line);
        for (int i = 0; i < 6; i++) {
            float y = -4.9f - 4.05f * i;
            for (float x = -half; x < half - 2; x += i % 5 ? 6.f : 3.f)
                m.in(Vec3{x + 1.5f, y, .004f}).flat(rect(i % 5 ? 2.9f : 2.96f, .14f));
            if (i < 5)
                for (float s : ends) m.in(at(s * 26, y - 2.02f, .004f) * Mat4::rotation_z(kPi)).print(std::to_string(i + 1), 1.5f);
        }
        // Hatched keep-out strip along the hatch cover laydown.
        for (float x = -half + 1; x < half - 1; x += 1.6f)
            m.of(amber).in(Vec3{x, -33.4f, .004f}).flat({{-.5f, -.6f}, {-.2f, -.6f}, {.5f, .6f}, {.2f, .6f}});
        // Oil shadow and tyre scrub in the lanes.
        auto stain = plain(out, "tyre_scrub", {.045f, .043f, .04f}, .06f, .7f, D::AsphaltPaving);
        for (int i = 0; i < 26; i++) {
            Rng g(seed.child("scrub", i));
            float x = g.range(-half + 6, half - 6), lane = -6.9f - 4.05f * g.range_int(0, 4);
            float side = g.chance(.5f) ? 1.f : -1.f, l = g.range(2, 9), bend = g.range(-.05f, .05f);
            for (float t : {-.16f, .16f})
                m.of(stain).in(at(x, lane + side * .95f + t, .003f) * Mat4::rotation_z(bend)).flat(rect(l, .2f, .09f));
        }
    }

    // Built after weathering, so it continues the untouched terrain paving.
    void hardstand() {
        make("Terminal hardstand", quay, asphalt).box({0, -26.6f, -.25f}, {2 * half, 38, .496f}, .01f);
    }

    // One corner: eight wheels under a two-stage equaliser.
    uint32_t bogie() {
        return proto("Eight wheel bogie", gear, blue, [&](Rig p) {
            p.box({0, 0, 2.62f}, {1.3f, 1.2f, .5f}, .04f);
            p.prism(rect(.72f, .72f, .04f), {-2.5f, 0, 2.2f}, {2.5f, 0, 2.2f});
            for (float s : ends) {
                auto q = p.in(Vec3{s * 2.2f, 0, 0});
                q.prism(rect(.62f, .5f, .04f), {-1.3f, 0, 1.5f}, {1.3f, 0, 1.5f});
                q.of(steel).tube({0, -.45f, 1.84f}, {0, .45f, 1.84f}, .12f, 14);
                for (float y : ends) q.in(facing({0, y * .37f, 1.82f}, Y * y)).plate({{-.36f, -.3f}, {.36f, -.3f}, {.16f, .3f}, {-.16f, .3f}}, .05f);
                for (float t : ends) {
                    auto b = q.in(Vec3{t * 1.08f, 0, 0});
                    for (float y : ends) {
                        b.in(facing({0, y * .26f, .72f}, Y * y)).plate({{-.92f, -.3f}, {.92f, -.3f}, {.92f, .1f}, {.35f, .5f}, {-.35f, .5f}, {-.92f, .1f}}, .045f);
                        b.of(steel).tube({0, y * .24f, 1.24f}, {0, y * .4f, 1.24f}, .09f, 12);
                    }
                    for (float u : ends) {
                        auto w = b.in(at(u * .46f, 0, .438f) * Mat4::rotation_x(-kHalfPi));
                        w.of(steel).turn({{0, -.09f}, {.4f, -.09f}, {.4f, .09f}, {0, .09f}}, 26);
                        for (float f : ends) w.of(rust).turn({{0, f * .105f - .017f}, {.45f, f * .105f - .017f}, {.44f, f * .105f + .017f}, {0, f * .105f + .017f}}, 26);
                        for (float y : ends) w.of(rust).tube({0, 0, y * .28f}, {0, 0, y * .34f}, .16f, 14);
                    }
                    if (t > 0) {
                        b.of(yellow).box({.05f, .62f, .72f}, {.42f, .46f, .4f}, .03f);
                        b.of(black).tube({.05f, .82f, .72f}, {.05f, 1.22f, .72f}, .17f, 14);
                    }
                }
            }
        });
    }

    void gantry() {
        auto r = make("Portal frame", portal, blue);
        auto trim = make("Portal fittings", portal, white);
        for (float y : {0.f, -gauge}) {
            r.girder({-legX - 1.6f, y, 3.65f}, {legX + 1.6f, y, 3.65f}, 1.35f, 1.55f);
            r.girder({-legX - .9f, y, crown}, {legX + .9f, y, crown}, 1.5f, 1.9f);
            for (float s : ends) {
                Vec3 foot{s * legX, y, 4.4f}, top{s * legX, y, crown - .9f};
                r.prism(rect(1.75f, 1.35f, .03f), foot, top, X, 2.2f, {.84f, 1.02f});
                for (float z = 7.4f; z < 32; z += 2.95f) r.shade(-.35f).box({s * legX, y, z}, {1.39f, lerpf(1.75f, 1.48f, (z - 4) / 29) + .03f, .03f});
                // Bolted site splices and haunches into the portal tie.
                for (float z : {13.95f, 24.f}) {
                    r.shade(.12f).box({s * legX, y, z}, {1.5f, 1.84f, .16f}, .01f);
                    for (int k = -4; k <= 4; k++)
                        for (float f : ends) trim.of(steel).tube({s * legX + k * .15f, y + f * .8f, z - .12f}, {s * legX + k * .15f, y + f * .8f, z + .12f}, .025f, 6);
                }
                trim.of(yellow).as(gear).box({s * (legX + 4.95f), y, 1.05f}, {.55f, .5f, .45f}, .03f);
                trim.of(black).as(gear).tube({s * (legX + 5.2f), y, 1.05f}, {s * (legX + 5.62f), y, 1.05f}, .2f, 16);
                trim.as(gear).of(blue).beam({s * (legX + 1.6f), y, 2.2f}, {s * (legX + 4.9f), y, 1.1f}, .22f, .26f);
            }
        }
        for (float s : ends) {
            float x = s * legX;
            r.girder({x, -.9f, 12.6f}, {x, -gauge + .9f, 12.6f}, 1.1f, 1.9f);
            r.girder({x, -.8f, crown - 1.5f}, {x, -gauge + .8f, crown - 1.5f}, .8f, 1.1f);
            // K bracing of the side frame in rolled pipe.
            Vec3 node{x, -gauge * .5f, 13.5f};
            for (float y : {-1.1f, -gauge + 1.1f}) {
                Vec3 end{x, y, 31.4f}, d = normalize(end - node);
                r.tube(node + d * .6f, end, .43f, 20);
                r.in(Mat4::from_basis(Y, Z, X, node + d * .9f)).plate({{-1.1f, -.9f}, {1.1f, -.9f}, {.7f, .8f}, {-.7f, .8f}}, .06f);
                for (float t : {.33f, .66f}) r.shade(.1f).tube(lerp(node, end, t) - d * .08f, lerp(node, end, t) + d * .08f, .5f, 20);
            }
            for (float y : {-.9f, -gauge + .9f})
                r.in(Mat4::from_basis(Y * (y < -9 ? 1.f : -1.f), Z, X, {x, y, 11.6f})).plate({{0, -2.2f}, {2.1f, 0}, {0, 0}}, .7f);
            trim.in(facing({x + s * .57f, -gauge * .27f, 12.62f}, X * s)).print("STS 04", 1.25f);
            trim.in(facing({x + s * .57f, -gauge * .74f, 12.62f}, X * s)).print("SWL 65 T", .8f);
        }
        std::vector<Mat4> feet;
        for (float y : {0.f, -gauge})
            for (float s : ends) feet.push_back(at(s * legX, y, 0) * Mat4::rotation_z(y < 0 ? kPi : 0));
        place(bogie(), feet);
        trim.in(facing({0, .69f, 3.65f}, Y)).print("PIER 7 TERMINAL", .9f);

        // Shore power reel on the landside sill.
        auto reel = trim.as(gear).in(facing({-4.2f, -gauge + 1.25f, 5.6f}, Y));
        for (float z : ends) {
            for (float q : {.62f, 2.05f}) {
                Path ring;
                for (int i = 0; i <= 36; i++) ring.push_back({q * std::cos(kTwoPi * i / 36), q * std::sin(kTwoPi * i / 36), z * .16f});
                reel.of(yellow).pipe(ring, .05f, 6);
            }
            for (int i = 0; i < 12; i++) {
                float a = kTwoPi * i / 12;
                Vec3 d{std::cos(a), std::sin(a), 0};
                reel.of(yellow).tube(d * .3f + Z * (z * .16f), d * 2.05f + Z * (z * .16f), .032f, 6);
            }
        }
        reel.of(black).turn({{0, -.12f}, {1.55f, -.12f}, {1.55f, .12f}, {0, .12f}}, 40);
        reel.of(grate).box({0, 0, -.6f}, {.7f, .7f, 1.f}, .03f);
        trim.as(gear).of(grate).box({3.4f, -gauge + .1f, 5.35f}, {2.6f, 1.1f, 1.9f}, .03f);
        for (int i = 0; i < 3; i++) trim.as(gear).of(white).box({2.55f + .85f * i, -gauge + .67f, 5.35f}, {.78f, .04f, 1.7f}, .01f);
    }

    void superstructure() {
        auto r = make("Boom and girders", boom, blue);
        for (float s : ends) {
            float x = s * girderX;
            r.girder({x, -gauge - back, girderZ}, {x, hinge - .35f, girderZ}, 1.05f, 2.05f);
            // Shallow taper over the outer third carries the aviation bands.
            float out0 = hinge + reach * .72f, tip = hinge + reach;
            r.girder({x, hinge + .35f, girderZ}, {x, out0, girderZ}, 1.05f, 2.05f);
            float step = (tip - out0) / 5;
            for (int i = 0; i < 5; i++) {
                float h0 = 2.05f - .16f * i, h1 = h0 - .16f, y = out0 + i * step;
                r.of(i < 2 ? blue : i % 2 ? white : red).prism(rect(1.05f, h0, .02f), {x, y, girderZ + 1.02f - .5f * h0}, {x, y + step, girderZ + 1.02f - .5f * h1}, Z, 1.6f, {1, h1 / h0});
            }
            // Boom hinge: paired lugs on a through pin.
            for (float t : {-.38f, 0.f, .38f}) {
                float side = t == 0 ? 1.f : -1.f;
                r.in(Mat4::from_basis(Y * side, Z, X * side, {x + t, hinge, girderZ + .55f})).plate({{-.35f, -.4f}, {.8f, -.85f}, {.8f, .5f}, {0, .42f}, {-.35f, .25f}}, .12f);
            }
            r.of(steel).tube({x - .62f, hinge, girderZ + .55f}, {x + .62f, hinge, girderZ + .55f}, .17f, 18);
            // Hangers between the girders and portal cross beams.
            for (float y : {0.f, -gauge})
                for (float t : ends) r.box({x + t * .4f, y, .5f * (girderZ + crown)}, {.1f, 1.3f, crown - girderZ - 1.5f}, .01f);
            // Trolley rail bracketed off the inner web.
            r.iron({x - s * .72f, -gauge - back + .4f, girderZ + .72f}, {x - s * .72f, hinge - .2f, girderZ + .72f}, .34f, .4f);
            r.iron({x - s * .72f, hinge + .2f, girderZ + .72f}, {x - s * .72f, tip - .4f, girderZ + .72f}, .34f, .4f);
            r.of(steel).as(rails).box({x - s * .72f, .5f * (tip - gauge - back), girderZ + .96f}, {.08f, tip + gauge + back - .8f, .08f});
        }
        for (float y : {hinge + reach - .3f, hinge + reach * .66f, hinge + reach * .33f, hinge + 1.2f, -gauge * .34f, -gauge * .68f, -gauge - back + .4f}) {
            bool tip = y > hinge + reach - 1;
            r.of(tip ? red : blue).girder({-girderX - .5f, y, girderZ - (tip ? .3f : -1.35f)}, {girderX + .5f, y, girderZ - (tip ? .3f : -1.35f)}, .8f, tip ? .9f : .6f, Z, 9);
        }

        auto a = make("Apex frame", apex, white);
        constexpr float peak = 54.f;
        for (float s : ends) {
            Vec3 foot{s * (legX - .1f), 0, crown + .8f}, top{s * 2.5f, -.7f, peak - .6f};
            a.prism(rect(1.05f, 1.2f, .03f), foot, top, X, 2.4f, {.72f, .75f});
            a.prism(rect(.6f, .7f, .02f), {s * girderX, -11.4f, girderZ + 1.f}, {s * 2.3f, -1.f, peak - 1.4f}, X, 2.4f, {.8f, .8f});
            a.of(blue).box({s * girderX, -11.4f, girderZ + 1.2f}, {.9f, 1.5f, .5f}, .03f);
            // Flat link stays, pinned at mid span so the boom can fold them.
            auto stay = [&](Vec3 p, Vec3 q, float w, int links) {
                Vec3 d = normalize(q - p);
                for (int i = 0; i < links; i++) {
                    Vec3 u = lerp(p, q, float(i) / links), v = lerp(p, q, float(i + 1) / links);
                    for (float t : ends) a.prism(rect(.05f, w, .01f), u + X * (t * .11f), v + X * (t * .11f), Z, 2.6f);
                    a.of(steel).tube(v - X * .25f, v + X * .25f, .11f, 14);
                    a.in(Mat4::from_basis(normalize(cross(X, d)), d, cross(normalize(cross(X, d)), d), v)).plate(rect(.55f, .8f, .2f), .1f);
                }
            };
            Vec3 pin{s * 2.55f, .1f, peak - .35f};
            stay(pin, {s * girderX, hinge + reach * .42f, girderZ + 1.35f}, .3f, 2);
            stay(pin, {s * girderX, hinge + reach * .86f, girderZ + 1.2f}, .34f, 4);
            stay({s * 2.5f, -1.4f, peak - .35f}, {s * (legX - .5f), -gauge, crown + 1.35f}, .34f, 3);
            for (float y : {hinge + reach * .42f, hinge + reach * .86f})
                a.of(blue).in(Mat4::from_basis(Y, Z, X, {s * girderX, y, girderZ + 1.1f})).plate({{-.7f, -.1f}, {.7f, -.1f}, {.25f, .5f}, {-.25f, .5f}}, .3f);
            a.of(blue).in(Mat4::from_basis(Y, Z, X, {s * (legX - .5f), -gauge, crown + 1.05f})).plate({{-.8f, -.1f}, {.8f, -.1f}, {.3f, .55f}, {-.3f, .55f}}, .3f);
        }
        a.girder({-3.4f, -.7f, peak - .5f}, {3.4f, -.7f, peak - .5f}, 1.1f, 1.1f);
        a.prism(rect(.6f, .6f, .03f), {-5.6f, -.35f, 44.5f}, {5.6f, -.35f, 44.5f});
        for (float x : {-1.5f, -.5f, .5f, 1.5f})
            for (float y : {.25f, -1.65f}) a.of(steel).tube({x - .06f, y, peak + .1f}, {x + .06f, y, peak + .1f}, .5f, 24);
        auto w = make("Apex platform", access, yellow);
        w.of(grate).box({0, -.7f, peak + .13f}, {7.4f, 3.6f, .05f});
        w.rail({{-3.7f, -2.5f, peak + .15f}, {3.7f, -2.5f, peak + .15f}, {3.7f, 1.1f, peak + .15f}, {-3.7f, 1.1f, peak + .15f}, {-3.7f, -2.5f, peak + .15f}}, .95f);
        for (float s : ends) {
            w.of(red).tube({s * 3.4f, -.7f, peak + .2f}, {s * 3.4f, -.7f, peak + 1.f}, .05f, 6);
            w.of(red).cone({s * 3.4f, -.7f, peak + .95f}, {s * 3.4f, -.7f, peak + 1.2f}, .13f, .1f, 12);
        }
    }

    void machinery() {
        auto r = make("Machinery house", house, white);
        constexpr float y0 = -29.3f, y1 = -14.6f, x = 3.9f, z0 = 35.4f, h = 5.f;
        float mid = .5f * (y0 + y1), l = y1 - y0;
        for (float y : {y0 + .8f, mid, y1 - .8f}) r.of(blue).iron({-x - 1, y, z0 - .4f}, {x + 1, y, z0 - .4f}, .35f, .6f);
        for (float s : ends)
            for (float y : {y0 + .8f, mid, y1 - .8f}) r.of(blue).box({s * girderX, y, .5f * (z0 - .7f + girderZ + 1)}, {.4f, .4f, z0 - girderZ - 1.7f});
        r.of(grate).box({0, mid, z0 - .05f}, {2 * x + 2.2f, l + 2.2f, .08f});
        r.of(dark).box({0, mid, z0 + .5f * h}, {2 * x - .3f, l - .3f, h - .3f});
        for (float s : ends) {
            r.in(facing({s * x, mid, z0 + .5f * h}, X * s)).sheet(l, h, .3f, .045f, 4);
            r.in(facing({0, mid + s * .5f * l, z0 + .5f * h}, Y * s)).sheet(2 * x, h, .3f, .045f, 4);
            for (float t : ends) r.of(blue).box({s * x, mid + t * .5f * l, z0 + .5f * h}, {.16f, .16f, h}, .01f);
            r.in(facing({0, mid + s * (.5f * l - .02f), z0 + h - .06f}, Y * s)).plate({{-x, 0}, {x, 0}, {x, .06f}, {0, .42f}, {-x, .06f}}, .05f);
            // Shallow gable with a blue verge.
            r.in(Mat4::translation({s * .5f * x, mid, z0 + h + .24f}) * Mat4::rotation_y(s * .085f)).box({}, {x + .28f, l + .5f, .06f}, .01f);
            for (float t = -.5f * l + .4f; t < .5f * l; t += .62f)
                r.shade(-.2f).in(Mat4::translation({s * .5f * x, mid + t, z0 + h + .285f}) * Mat4::rotation_y(s * .085f)).box({}, {x + .28f, .04f, .04f});
            r.of(blue).box({s * (x + .13f), mid, z0 + h - .02f}, {.05f, l + .5f, .28f}, .01f);
            for (int i = 0; i < 4; i++) {
                auto v = r.in(facing({s * (x + .02f), y0 + 2.6f + 3.1f * i, z0 + 3.3f}, X * s));
                v.of(dark).box({}, {1.5f, 1.f, .03f});
                for (int k = -4; k <= 4; k++) v.of(grate).in(at(0, k * .11f, .04f) * Mat4::rotation_x(.7f)).box({}, {1.5f, .11f, .012f});
                v.beam({-.78f, -.55f, .03f}, {-.78f, .55f, .03f}, .07f, .07f);
                v.beam({.78f, -.55f, .03f}, {.78f, .55f, .03f}, .07f, .07f);
            }
            r.of(blue).in(facing({s * (x + .015f), y1 - 1.1f, z0 + 1.05f}, X * s)).box({}, {.95f, 2.1f, .05f}, .01f);
        }
        r.of(grate).box({-1.6f, y0 + 3, z0 + h + .75f}, {1.7f, 2.2f, .9f}, .04f);
        for (float t : {-.5f, .5f}) r.of(black).tube({-1.6f, y0 + 3 + t, z0 + h + 1.2f}, {-1.6f, y0 + 3 + t, z0 + h + 1.27f}, .4f, 20);
        r.of(grate).cone({1.7f, y1 - 3, z0 + h + .2f}, {1.7f, y1 - 3, z0 + h + .95f}, .3f, .3f, 18);
        r.of(grate).cone({1.7f, y1 - 3, z0 + h + 1.f}, {1.7f, y1 - 3, z0 + h + 1.25f}, .5f, .12f, 18);
        r.of(blue).in(facing({0, y1 + .02f, z0 + 2.4f}, Y)).print("STS 04", 1.5f);
        // Service hoist beam over the backreach opening.
        r.of(yellow).iron({0, y0 - 2.6f, z0 + 4.2f}, {0, y0 + .5f, z0 + 4.2f}, .2f, .36f);
        auto w = make("House deck rails", access, yellow);
        float X1 = x + 1.05f, Y0 = y0 - 1.05f, Y1 = y1 + 1.05f;
        w.rail({{-X1, Y0, z0}, {X1, Y0, z0}, {X1, Y1, z0}, {-X1, Y1, z0}, {-X1, Y0, z0}});
        // Electrical room slung on the backreach.
        auto e = make("Electrical room", house, white);
        e.box({0, -gauge - .5f * back - 2, girderZ + 2.6f}, {5.2f, back * .42f, 2.5f}, .05f);
        for (float s : ends) e.of(grate).box({s * 1.3f, -gauge - .5f * back - 2, girderZ + 4.1f}, {1.4f, 1.8f, .6f}, .05f);
        for (float t : {-.3f, 0.f, .3f})
            for (float s : ends) e.of(blue).box({s * 2.62f, -gauge - .5f * back - 2 + t * back * .42f, girderZ + 2.4f}, {.04f, .9f, 1.9f}, .01f);
    }

    void walkways() {
        auto w = make("Walkways and stairs", access, yellow);
        float tip = hinge + reach, tail = -gauge - back;
        for (float s : ends) {
            float x = s * (girderX + 1.05f), z = girderZ + .5f;
            int side = s > 0 ? 2 : 1;
            w.walk({x, tail, z}, {x, hinge - .4f, z}, .85f, grate, side);
            w.walk({x, hinge + .4f, z}, {x, tip - .2f, z}, .85f, grate, side);
            for (float y = tail + 1; y < tip; y += 3.1f) w.of(blue).beam({s * (girderX + .5f), y, z - .55f}, {x + s * .4f, y, z - .1f}, .07f, .1f);
        }
        w.walk({-girderX - 1.4f, tip + .35f, girderZ + .5f}, {girderX + 1.4f, tip + .35f, girderZ + .5f}, .9f, grate, 2);
        w.walk({girderX + 1.4f, tail - .4f, girderZ + .5f}, {-girderX - 1.4f, tail - .4f, girderZ + .5f}, .9f, grate, 2);
        for (float s : ends) {
            w.walk({s * (legX + .95f), -gauge + 1, 13.65f}, {s * (legX + .95f), -1.f, 13.65f}, .85f, grate, 3);
            w.walk({s * (legX - 4.3f), -gauge + 1.2f, crown + .98f}, {s * (legX + .5f), -gauge + 1.2f, crown + .98f}, .9f, grate, 3);
        }
        // Switchback stair up the landside leg, tied back to it every flight.
        constexpr float rise = 3.02f;
        int n = 11;
        Vec3 base{legX + 1.55f, -gauge + 1.6f, .25f};
        w.flights(base, Y, X, .8f, 3.7f, rise, n, grate);
        w.of(blue).box(base + Vec3{.45f, -.5f, 1.8f}, {2.1f, .2f, .2f});
        for (int i = 1; i <= n; i++) w.of(blue).beam({legX + .6f, -gauge, base.z + i * rise - .12f}, {base.x + 1.6f, base.y + (i % 2 ? 3.7f : 0.f), base.z + i * rise - .12f}, .1f, .16f);
        for (float y : {-.95f, 4.65f})
            for (float t : {-.52f, 1.4f}) w.of(blue).prism(rect(.12f, .12f), base + Vec3{t + .02f, y, 0}, base + Vec3{t + .02f, y, n * rise + 1}, X, 3);
        w.of(yellow).in(Mat4::translation({legX * .5f, -.98f, 0})).ladder({legX * .5f - 1.8f, .2f, crown + 1}, -Y, 9.f);
        // Lift mast on the opposite leg.
        auto m = make("Service lift", access, white);
        Vec3 c{-legX - 1.75f, -gauge, 0};
        for (float s : ends)
            for (float t : ends) m.prism(rect(.09f, .09f), c + Vec3{s * .35f, t * .35f, .3f}, c + Vec3{s * .35f, t * .35f, 33}, Y, 3);
        for (int i = 0; i < 26; i++)
            for (int k = 0; k < 4; k++) {
                float a = kHalfPi * k, z = .5f + 1.25f * i;
                Vec3 u{.35f * (std::cos(a) - std::sin(a)), .35f * (std::sin(a) + std::cos(a)), z}, v{.35f * (-std::sin(a) - std::cos(a)), .35f * (std::cos(a) - std::sin(a)), z + 1.25f};
                m.tube(c + u, c + v, .025f, 5);
            }
        m.of(yellow).box(c + Vec3{-1.15f, 0, 7.4f}, {1.4f, 1.5f, 2.4f}, .04f);
        // Floodlight bars below the girders.
        std::vector<Mat4> lamps;
        for (float s : ends)
            for (float y : {tip - 9, hinge + reach * .5f, hinge + 6, -7.f, -22.f}) lamps.push_back(at(s * (girderX + .3f), y, girderZ - 1.05f));
        for (float y : {.9f, -gauge - .9f})
            for (float s : ends) lamps.push_back(at(s * 6.2f, y, crown - 1.05f));
        place(proto("Twin floodlight", access, grate, [&](Rig p) {
                  p.beam({-.7f, 0, -.08f}, {.7f, 0, -.08f}, .08f, .08f);
                  for (float s : ends) {
                      auto q = p.in(at(s * .42f, 0, -.32f) * Mat4::rotation_x(.3f));
                      q.box({}, {.6f, .5f, .2f}, .03f);
                      q.of(lens).box({0, 0, -.1f}, {.52f, .42f, .02f});
                  }
              }), lamps);
    }

    void hook() {
        float y = trolley, z = girderZ + 1.42f;
        auto t = make("Trolley", cab, yellow);
        for (float s : ends) {
            t.beam({s * 2.45f, y - 3.f, z}, {s * 2.45f, y + 3.f, z}, .4f, .5f);
            t.beam({-2.5f, y + s * 1.55f, z}, {2.5f, y + s * 1.55f, z}, .5f, .55f);
            t.beam({-2.5f, y + s * 2.8f, z}, {2.5f, y + s * 2.8f, z}, .3f, .4f);
            for (float u : ends) {
                t.of(steel).tube({s * 2.48f - .08f, y + u * 2.4f, z - .1f}, {s * 2.48f + .08f, y + u * 2.4f, z - .1f}, .33f, 22);
                for (float k : {-.09f, .09f}) t.of(steel).tube({s * 1.55f + k - .035f, y + u * .52f, z + .3f}, {s * 1.55f + k + .035f, y + u * .52f, z + .3f}, .4f, 22);
                t.box({s * 1.55f, y + u * .52f, z + .1f}, {.5f, .14f, .5f}, .02f);
            }
            t.as(access).rail({{s * 2.7f, y - 3.1f, z + .26f}, {s * 2.7f, y + 3.1f, z + .26f}}, 1.f);
        }
        t.of(grate).box({0, y - 2.2f, z + .28f}, {4.6f, .9f, .05f});
        // The cab rides landside of the load so the operator looks down the ropes.
        float cy = y - 4.2f, drop = 3.4f;
        for (float s : ends) {
            t.of(white).beam({s * .85f, cy - .9f, girderZ + 1.3f}, {s * .85f, cy - .9f, girderZ - drop}, .16f, .2f);
            t.of(white).beam({s * .85f, cy + .9f, girderZ + 1.3f}, {s * .85f, cy + .9f, girderZ - drop}, .16f, .2f);
            t.of(white).beam({s * .85f, cy - 1.1f, girderZ + 1.3f}, {s * .85f, y - 2.8f, girderZ + 1.3f}, .2f, .24f);
        }
        cabin(t.in(at(0, cy, girderZ - drop)), white, dark, glass, {1.2f, 1.6f, 1.25f});
        t.as(access).of(yellow).walk({1.65f, cy - 1.8f, girderZ - drop - 2.6f}, {1.65f, cy + 1.2f, girderZ - drop - 2.6f}, .75f, grate, 2);
        t.as(access).ladder({1.35f, cy - 1.3f, girderZ - drop - 2.5f}, X, 5.2f, false);

        // Load hangs off plumb by the wind.
        Mat4 load = Mat4::translation({0, y, girderZ + 1.7f}) * Mat4::rotation_y(sway) * at(0, 0, hoist - girderZ - 1.7f) * Mat4::rotation_z(sway * .6f);
        auto g = make("Spreader", lift, yellow, load);
        spreader(g, yellow, steel, black);
        box40(make("Suspended container", cargo, white, load * at(0, 0, -2.896f)), boxes[2], steel, dark);

        CurveSet c;
        c.name = "Hoist and trolley ropes";
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = rope;
        c.part = ropes;
        auto wire = [&](const Path &p, float r) { c.add_strand(p, std::vector<float>(p.size(), r)); };
        auto line2 = [&](Vec3 a, Vec3 b, float r, float drop = 0) { wire(sag(a, b, drop, drop > 0 ? 14 : 3), r); };
        for (float s : ends)
            for (float u : ends)
                for (float k : {-.09f, .09f})
                    for (float e : ends) line2({s * 1.55f + k, y + u * .52f + e * .38f, z + .3f}, load.transform_point({s * 1.55f + .4f * k, u * .52f + e * .34f, 1.5f}), .017f);
        // Hoist and traction parts run the full girder to the tip sheaves.
        for (float x : {-1.7f, -1.4f, 1.4f, 1.7f}) {
            line2({x, -15, girderZ + 1.7f}, {x, y - .5f, girderZ + 1.95f}, .016f, .22f);
            line2({x, y + .5f, girderZ + 1.95f}, {x, hinge + reach - .3f, girderZ + .4f}, .016f, .5f);
        }
        for (float x : {-1.5f, -.5f, .5f, 1.5f}) {
            line2({x, .6f, 54.2f}, {x * .7f, hinge + reach * .66f, girderZ + 1.8f}, .018f, .5f);
            line2({x, -1.9f, 54.3f}, {x * .9f, -16, 40.6f}, .018f, .2f);
        }
        // Festoon loops along the boom.
        for (int i = 0; i < 26; i++) {
            float a = -28 + 1.22f * i;
            line2({girderX - 1.35f, a, girderZ - .2f}, {girderX - 1.35f, a + 1.2f, girderZ - .2f}, .04f, 1.f);
        }
        line2({-4.2f - 1.5f, -gauge + 1.25f, 5.2f}, {-4.2f - 1.7f, -gauge + 1.25f, .02f}, .035f);
        out.curves.push_back(std::move(c));
        for (float x : {-1.6f, 1.6f})
            for (float s : {-.12f, .12f}) t.of(steel).as(boom).tube({x + s - .04f, hinge + reach - .3f, girderZ + .3f}, {x + s + .04f, hinge + reach - .3f, girderZ + .3f}, .42f, 22);
    }

    void traffic() {
        std::vector<uint32_t> id;
        for (auto &b : boxes) id.push_back(proto(("Container " + b.line).c_str(), cargo, b.skin, [&](Rig p) { box40(p, b, steel, dark); }));
        std::vector<std::vector<Mat4>> at40(boxes.size());
        Rng g(seed.child("stow"));
        // Export boxes grounded beneath the backreach beside two hatch covers.
        for (int bay = 0; bay < 2; bay++)
            for (int row = 0; row < 3; row++) {
                int tiers = g.range_int(1, 3);
                for (int k = 0; k < tiers; k++) {
                    float jx = g.range(-.05f, .05f), jy = g.range(-.03f, .03f);
                    float flip = g.chance(.5f) ? 0 : kPi;
                    at40[g.range_int(0, int(boxes.size()) - 1)].push_back(at(-26.6f + 12.8f * bay + jx, -36.2f - 2.75f * row + jy, 2.9f * k) * Mat4::rotation_z(flip));
                }
            }
        auto h = make("Hatch covers", cargo, boxes[0].skin);
        auto lid = paint(out, "hatch_cover_red_lead", {.2f, .05f, .03f}, .24f, .62f, .04f);
        for (int i = 0; i < 2; i++) {
            auto q = h.of(lid).shade(i ? .2f : -.15f).in(at(9.5f + .3f * i, -39.4f + .12f * i, .95f * i) * Mat4::rotation_z(.012f - .03f * i));
            q.box({0, 0, .72f}, {13.2f, 9.6f, .05f}, .01f);
            for (float u = -6.5f; u < 6.6f; u += 1.3f) q.box({u, 0, .42f}, {.05f, 9.5f, .56f});
            for (float v = -4.7f; v < 4.8f; v += 2.35f) q.box({0, v, .42f}, {13.1f, .05f, .6f});
            for (float s : ends)
                for (float t : {-3.6f, -1.2f, 1.2f, 3.6f}) q.of(grate).box({s * 6.f, t, .8f}, {.3f, .28f, .13f}, .02f);
        }
        for (float u : {-5.f, 0.f, 5.f}) h.of(mat_id(B::WeatheredTimber)).box({9.5f + u, -39.4f, .07f}, {.3f, 9.8f, .14f}, .01f);

        uint32_t rig = proto("Terminal tractor", trucks, white, [&](Rig p) { tractor(p, red, black, dark, grate, amber); });
        place(rig, {at(-11.f, -11.f, 0), at(17.f, -15.f, 0) * Mat4::rotation_z(kPi)});
        // Orient container doors toward the rear of each terminal chassis (-X in local chassis frame).
        at40[4].push_back(at(-11.15f, -11.f, 1.42f) * Mat4::rotation_z(kPi));
        at40[1].push_back(at(17.15f, -15.f, 1.42f));
        for (size_t i = 0; i < boxes.size(); i++)
            if (!at40[i].empty()) place(id[i], at40[i]);
    }

    // Primer failure concentrates at the splash zone, flange edges and splices.
    void corrosion() {
        auto r = make("Coating breakdown", portal, rust);
        int n = int(150 * wear);
        for (int i = 0; i < n; i++) {
            Rng g(seed.child("scab", i));
            float s = g.chance(.5f) ? 1.f : -1.f, y = g.chance(.5f) ? 0.f : -gauge;
            float z = 4.6f + 27 * std::pow(g.uniform(), 1.8f), u = g.range(-.55f, .55f), size = g.range(.02f, .085f), run = g.range(.1f, .9f);
            bool seaward = g.chance(.5f);
            float w = .5f * lerpf(1.75f, 1.47f, (z - 4.4f) / 28.7f), o = g.chance(.5f) ? 1.f : -1.f;
            if (seaward) r.in(facing({s * legX + u, y + o * (w + .008f), z}, Y * o)).scab(g, size, run);
            else r.in(facing({s * legX + o * (.675f + .02f * (z - 4) / 29 + .008f), y + u, z}, X * o)).scab(g, size, run);
        }
        for (int i = 0; i < n; i++) {
            Rng g(seed.child("boom", i));
            float s = g.chance(.5f) ? 1.f : -1.f, o = g.chance(.5f) ? 1.f : -1.f;
            float y = g.range(-gauge - back + .5f, hinge + reach * .7f), z = g.range(.1f, .95f), size = g.range(.015f, .06f), run = g.range(.1f, .8f);
            r.as(boom).in(facing({s * girderX + o * .533f, y, girderZ + z}, X * o)).scab(g, size, run);
        }
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out.asset_name = "ship_to_shore_gantry_crane";
    out.category = "structure.maritime";
    out.meshes.reserve(64); // Rigs keep pointers into this list while they build.
    float reach = clampf(params.get_float("outreach", 44.6f), 30, 65);
    float wear = saturate(env.weathering * (.55f + .7f * env.age));
    Crane c{out, seed, env, reach, clampf(params.get_float("backreach", 15), 8, 22), wear,
            clampf(params.get_float("trolley", 3.6f), -20, reach - 6), clampf(params.get_float("hoist", 13.5f), 3.1f, 24),
            deg_to_rad(1.1f + 7 * saturate(env.wind_damage))};
    c.materials(params.get_string("color", "blue") == "red");
    c.wharf();
    c.gantry();
    c.superstructure();
    c.machinery();
    c.walkways();
    c.hook();
    c.traffic();
    c.corrosion();
    weather(out, seed.child("weather"), wear);
    c.hardstand();

    // A finger pier: graded hardstand between two dredged basins. The bounds
    // fall on terrain grid rows so the shoreline stays straight past the asset.
    CutoutVolume yard;
    yard.center = {0, -30, 0};
    yard.half_extents = {1500, 40, 2};
    yard.target_z = -.03f;
    yard.blend_width = 0;
    yard.surface_material = c.asphalt;
    out.cutouts.push_back(yard);
    for (float edge : {3.2f, -66.8f}) {
        CutoutVolume basin;
        basin.kind = CutoutVolume::Kind::ChannelTrough;
        basin.center = {0, edge + std::copysign(1500.f, edge), 0};
        basin.half_extents = {1500, 1500, 4};
        basin.target_z = tide;
        basin.blend_width = 0;
        basin.surface_material = mat_id(B::ShallowWater);
        out.cutouts.push_back(basin);
    }

    auto &h = out.terrain_hint;
    h.patch_radius = 1350;
    h.slope_deg = 0;
    h.relief_amplitude = 0;
    h.ground_material = h.accent_material = mat_id(B::ShallowWater);
    h.accent_radius = 0;
    h.scatter_grass = false;
    h.preferred_camera_dist = 60;
    h.preferred_target_z = 24;
    out.estimated_mass_kg = 1.32e6;
    geom_ops::populate_surface_attrs(out);
    out.bounds = geom_ops::compute_asset_bounds(out);
    return true;
}

} // namespace

SIERRA_DEFINE_ASSET("ship_to_shore_gantry_crane", "structure.maritime",
                    "Post-Panamax ship-to-shore container gantry crane working a 40 ft box over a concrete quay", generate)
