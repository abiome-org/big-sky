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

// Replace the corners of a polyline with short arcs.
Path fillet(const Path &p, float r, int n = 5) {
    Path q{p.front()};
    for (size_t i = 1; i + 1 < p.size(); i++) {
        Vec3 a = p[i - 1] - p[i], b = p[i + 1] - p[i];
        float d = std::min({r, .48f * length(a), .48f * length(b)});
        Vec3 s = p[i] + normalize(a) * d, e = p[i] + normalize(b) * d;
        for (int k = 0; k <= n; k++) {
            float t = float(k) / n;
            q.push_back(s * ((1 - t) * (1 - t)) + p[i] * (2 * t * (1 - t)) + e * (t * t));
        }
    }
    q.push_back(p.back());
    return q;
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

// Yard tractor under a 40 ft skeletal chassis, heading +X. A box sits on z = 1.42.
void tractor(Rig p, MaterialId red, MaterialId black, MaterialId dark, MaterialId grate, MaterialId amber) {
    for (float s : ends) p.of(red).iron({-6.3f, s * .5f, 1.2f}, {6.f, s * .5f, 1.2f}, .16f, .32f);
    for (float x : {-6.1f, -2.f, 2.f, 5.9f}) p.of(red).box({x, 0, 1.3f}, {.26f, 2.44f, .22f}, .02f);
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

// Earthmover tyre rolling along X with its axle on Y, centre at (0, 0, r - squash).
// The contact patch is pressed flat on z = 0 and the sidewall bulges above it.
void tyre(Rig p, MaterialId rubber, MaterialId rim, float r, float w, float squash = .045f, int lugs = 26) {
    Mesh m;
    float h = .5f * w, c = r - squash;
    Rig q{&m, p.part, rubber, Mat4::translation({0, 0, c}) * Mat4::rotation_x(-kHalfPi)};
    q.turn({{.52f * r, -.8f * h}, {.62f * r, -.93f * h}, {.8f * r, -h}, {.93f * r, -.95f * h}, {.965f * r, -.8f * h},
            {.975f * r, 0}, {.965f * r, .8f * h}, {.93f * r, .95f * h}, {.8f * r, h}, {.62f * r, .93f * h}, {.52f * r, .8f * h}}, 56, true);
    for (int i = 0; i < lugs; i++)
        for (float s : ends) {
            float a = kTwoPi * (i + (s > 0 ? .5f : 0)) / lugs;
            Vec3 o{std::cos(a), std::sin(a), 0}, t = cross(Z, o);
            Vec3 e = normalize(Z * s + t * .38f);
            q.in(Mat4::from_basis(cross(e, o), e, o, o * (.975f * r) + Z * (s * .47f * h)))
                .box({}, {kTwoPi * r / lugs * .52f, .98f * h, .055f * r}, .008f);
        }
    for (auto &v : m.positions) {
        float low = saturate((.35f * r - v.z) / (.35f * r));
        v.y *= 1 + .09f * low * low;
        v.z = std::max(v.z, -.004f);
    }
    geom_ops::compute_normals(m);
    geom_ops::compute_tangents(m);
    p.add(m);
    auto d = p.of(rim).in(Mat4::translation({0, 0, c}));
    for (float s : ends) {
        auto f = d.in(Mat4::rotation_x(-s * kHalfPi));
        f.turn({{.5f * r, .84f * h}, {.545f * r, .86f * h}, {.55f * r, .8f * h}}, 40);
        f.turn({{.51f * r, .86f * h}, {.49f * r, .84f * h}, {.46f * r, .42f * h}, {.3f * r, .3f * h}, {.27f * r, .5f * h}, {.2f * r, .56f * h}, {0, .56f * h}}, 40);
        // Rising profiles face outward, so the dish is closed by a second pass seen from outside.
        f.turn({{0, .3f * h}, {.3f * r, .3f * h}}, 32);
        for (int i = 0; i < 12; i++) {
            float a = kTwoPi * i / 12;
            Vec3 o{.36f * r * std::cos(a), .36f * r * std::sin(a), .3f * h};
            f.tube(o, o + Z * .05f, .022f, 6);
        }
    }
}

// Runway level is z = 0. The portal spans X and travels along Y.
constexpr float track = 11.75f, post = 3.25f, sill = 2.25f, row0 = -8.55f, pitch = 2.79f;
constexpr float beamY = 2.75f, beamZ = 15.75f, beamH = 1.45f, yardX = 15.5f, yardY = 21.f;

struct Rtg {
    AssetGeometry &out;
    Seed seed;
    const EnvState &env;
    float wear, trolley, sway;
    int stowed;

    PartId floor = out.register_part("Runway strips and yard", "ground.pavement");
    PartId marks = out.register_part("Yard markings", "ground.marking");
    PartId wheels = out.register_part("Steered tyre bogies", "crane.wheel");
    PartId frame = out.register_part("Portal frame", "crane.structure");
    PartId power = out.register_part("Diesel generator and switchgear", "crane.machinery");
    PartId access = out.register_part("Ladders and guardrails", "crane.access");
    PartId winch = out.register_part("Trolley and hoist", "crane.trolley");
    PartId cab = out.register_part("Operator cab", "crane.cab");
    PartId lift = out.register_part("Spreader", "crane.spreader");
    PartId cargo = out.register_part("ISO containers", "cargo.container");
    PartId trucks = out.register_part("Terminal tractor", "vehicle.truck");
    PartId ropes = out.register_part("Hoist ropes and festoon", "crane.rope");

    MaterialId hull{}, white{}, yellow{}, red{}, grate{}, steel{}, rope{}, black{}, dark{}, rust{}, glass{}, lens{}, strip{}, asphalt{}, line{}, amber{}, scrub{};
    std::vector<Livery> boxes{};

    void materials(const std::string &color) {
        if (color == "yellow") hull = paint(out, "rtg_yellow", {.58f, .29f, .016f}, .52f);
        else if (color == "blue") hull = paint(out, "rtg_blue", {.015f, .078f, .22f}, .14f);
        else hull = paint(out, "rtg_orange", {.47f, .088f, .012f}, .5f);
        white = paint(out, "cabin_white", {.55f, .555f, .535f}, .6f);
        yellow = paint(out, "safety_yellow", {.6f, .32f, .018f}, .56f);
        red = paint(out, "chassis_red", {.3f, .03f, .02f}, .36f);
        grate = metal(out, "galvanised_grating", {.2f, .212f, .22f}, .19f, .56f, .6f);
        steel = metal(out, "polished_running_steel", {.33f, .32f, .31f}, .33f, .3f, .92f);
        rope = metal(out, "greased_wire_rope", {.045f, .043f, .04f}, .06f, .5f, .5f);
        black = plain(out, "tyre_rubber", {.021f, .0205f, .02f}, .034f, .84f);
        scrub = plain(out, "tyre_scrub", {.04f, .038f, .036f}, .055f, .74f, D::AsphaltPaving);
        lens = metal(out, "floodlight_lens", {.62f, .63f, .62f}, .6f, .2f, .4f);
        strip = pavement(out, "runway_concrete", {.215f, .2f, .172f}, .25f);
        line = plain(out, "road_paint", {.52f, .51f, .47f}, .55f, .7f);
        amber = plain(out, "edge_paint", {.52f, .3f, .03f}, .5f, .7f);
        dark = mat_id(B::DarkInterior), rust = mat_id(B::RustedSteel), glass = mat_id(B::ArchitecturalGlass), asphalt = mat_id(B::AsphaltWeathered);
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

    void yard() {
        auto r = make("Yard slab", floor, asphalt);
        for (float s : ends) {
            // Turning pads where the bogies slew for a block change.
            for (float t : ends) {
                r.of(strip).shade(.12f * s * t).box({s * track, t * (yardY - 2.f), -.23f}, {4.f, 3.98f, .47f}, .012f);
                auto pad = r.in(Vec3{s * track, t * (yardY - 2.f), .006f});
                Poly ring;
                for (int i = 0; i < 28; i++) ring.push_back({1.35f * std::cos(kTwoPi * i / 28), 1.35f * std::sin(kTwoPi * i / 28)});
                for (int i = 0; i < 28; i++) {
                    Vec2 a = ring[i], c = ring[(i + 1) % 28];
                    pad.of(scrub).flat({a * .72f, a, c, c * .72f});
                }
            }
            for (int i = 0; i < 7; i++) {
                Rng g(seed.child("strip", i * 2 + (s > 0)));
                r.of(strip).shade(g.range(-.3f, .3f)).box({s * track, -14.55f + 4.85f * i, -.23f}, {2.1f, 4.825f, .474f}, .01f);
            }
        }
        // Bearing pads under the corner castings of each ground slot.
        for (float y : {0.f, -13.1f})
            for (float e : ends) r.of(strip).shade(e * .1f).box({row0 + 2.5f * pitch, y + e * 5.96f, -.2f}, {6 * pitch + .3f, .74f, .416f}, .01f);
        auto m = make("Yard paint", marks, line);
        for (float y : {0.f, -13.1f}) {
            for (int i = 0; i <= 6; i++) m.in(Vec3{row0 + (i - .5f) * pitch, y, .013f}).flat(rect(.1f, 12.4f));
            for (float e : ends) m.in(Vec3{row0 + 2.5f * pitch, y + e * 6.42f, .013f}).flat(rect(6 * pitch, .1f));
            for (int i = 0; i < 6; i++) m.of(amber).in(at(row0 + i * pitch, y + 6.95f, .013f) * Mat4::rotation_z(kPi)).print(std::string("B") + std::to_string(i + 1), .55f);
        }
        for (float s : ends)
            for (float t : {-1.2f, 1.2f}) m.of(amber).in(Vec3{s * track + t, 0, .008f}).flat(rect(.12f, 2 * yardY - .1f));
        for (float x : {6.95f, 10.4f})
            for (float y = -20; y < 20; y += 2.6f) m.in(Vec3{x, y + .8f, .008f}).flat(rect(.12f, 1.5f));
        // Steering pivots scrub black fans into the runway.
        for (float s : ends)
            for (int i = 0; i < 9; i++) {
                Rng g(seed.child("scrub", i + (s > 0 ? 50 : 0)));
                float y = g.range(-19, 19), x = s * track + g.range(-.35f, .35f), turn = g.range(-.05f, .05f), l = g.range(2, 9);
                l = std::min(l, 2 * (yardY - std::abs(y)));
                m.of(scrub).in(at(x, y, .0085f) * Mat4::rotation_z(turn)).flat(rect(.34f, l, .12f));
            }
        for (int i = 0; i < 14; i++) {
            Rng g(seed.child("lane", i));
            float x = 8.7f + (g.chance(.5f) ? .98f : -.98f) + g.range(-.12f, .12f), y = g.range(-16, 16), l = g.range(1.5f, 8);
            m.of(scrub).in(Vec3{x, y, .0055f}).flat(rect(.22f, l, .08f));
        }
    }

    // Built after weathering, so it continues the untouched terrain paving.
    void hardstand() {
        make("Yard hardstand", floor, asphalt).box({0, 0, -.3f}, {2 * yardX, 2 * yardY, .592f}, .01f);
    }

    void bogies() {
        auto r = make("Bogie housings", wheels, hull);
        std::vector<Mat4> xf;
        constexpr float R = .8f;
        for (float s : ends)
            for (float t : ends) {
                auto p = r.in(Vec3{s * track, t * post, 0});
                for (float u : ends) xf.push_back(at(s * track, t * post + u * .98f, 0) * Mat4::rotation_z(kHalfPi + (u < 0 ? kPi : 0)));
                p.box({0, 0, 1.8f}, {1.0f, 2.9f, .24f}, .03f);
                p.of(steel).tube({0, 0, 1.86f}, {0, 0, 2.02f}, .52f, 32);
                for (float x : ends) {
                    p.in(facing({x * .44f, 0, 1.2f}, X * x)).plate({{-1.35f, -.5f}, {1.35f, -.5f}, {1.45f, .1f}, {1.45f, .5f}, {-1.45f, .5f}, {-1.45f, .1f}}, .06f);
                    for (float u : ends) p.of(steel).tube({x * .4f, u * .98f, R - .045f}, {x * .56f, u * .98f, R - .045f}, .17f, 16);
                }
                p.of(yellow).box({s * .74f, .1f, .95f}, {.5f, .55f, .5f}, .04f);
                p.of(black).tube({s * .98f, .1f, .95f}, {s * 1.4f, .1f, .95f}, .2f, 18);
                p.of(grate).box({s * 1.41f, .1f, .95f}, {.05f, .34f, .34f}, .02f);
                p.of(grate).prism(rect(.12f, .3f), {s * .52f, -.98f, R}, {s * .52f, .98f, R});
                // Debris guard and travel-warning beacon at the outer end.
                p.of(yellow).box({0, t * 1.98f, .55f}, {1.15f, .06f, .5f}, .02f);
                for (float x : {-.5f, .5f}) p.of(yellow).beam({x, t * 1.4f, 1.4f}, {x, t * 1.96f, .6f}, .06f, .08f);
                for (int k = 0; k < 5; k++) p.of(dark).in(facing({-.46f + .23f * k, t * 2.012f, .55f}, Y * t)).flat({{-.1f, -.24f}, {-.02f, -.24f}, {.1f, .24f}, {.02f, .24f}});
                p.of(red).cone({.4f, t * 1.5f, 1.92f}, {.4f, t * 1.5f, 2.12f}, .07f, .05f, 10);
            }
        place(proto("16.00-25 tyre", wheels, black, [&](Rig p) { tyre(p, black, white, R, .46f, .045f, 24); }), xf);
    }

    void portal() {
        auto r = make("Portal frame", frame, hull);
        auto trim = make("Portal fittings", frame, white);
        for (float s : ends) {
            float x = s * track;
            r.girder({x, -post - 1.2f, sill + .22f}, {x, post + 1.2f, sill + .22f}, .8f, .92f, Z, 1.6f);
            for (float t : ends) {
                Vec3 foot{x, t * post, sill + .65f}, top{x, t * beamY, beamZ - .5f * beamH};
                r.prism(rect(.66f, .84f, .025f), foot, top, X, 1.8f, {1.05f, 1});
                for (float z : {6.4f, 10.2f}) {
                    float y = lerpf(foot.y, top.y, (z - foot.z) / (top.z - foot.z));
                    r.shade(-.15f).box({x, y, z}, {.96f, .82f, .1f}, .01f);
                    for (int k = -2; k <= 2; k++)
                        for (float e : ends) trim.of(steel).tube({x + e * .445f, y + .16f * k, z - .09f}, {x + e * .445f, y + .16f * k, z + .09f}, .02f, 6);
                }
                r.in(facing({x, t * (beamY + .02f), beamZ - .5f * beamH - .06f}, Y)).plate({{-.75f, 0}, {.75f, 0}, {.5f, .06f}, {-.5f, .06f}}, 1.1f);
                // Haunch into the main girder.
                r.in(facing({x - s * .42f, t * beamY, beamZ - .5f * beamH}, Y * -s)).plate({{0, 0}, {0, -1.5f}, {.95f, 0}}, .5f);
            }
            r.beam({x, -beamY, beamZ - .1f}, {x, beamY, beamZ - .1f}, .7f, .9f);
            r.beam({x, -post, 6.9f}, {x, post, 6.9f}, .42f, .5f);
            // Wind brace above the machinery bay.
            for (float t : ends) r.tube({x, t * (beamY - .25f), beamZ - 1.f}, {x, -t * (post - .45f), 7.2f}, .1f, 12);
        }
        for (float t : ends) {
            float y = t * beamY;
            r.girder({-track - 1.1f, y, beamZ}, {track + 1.1f, y, beamZ}, .72f, beamH, Z, 1.9f);
            r.of(steel).box({0, y, beamZ + .5f * beamH + .06f}, {2 * track + 1.8f, .08f, .1f}, .01f);
            r.box({0, y, beamZ + .5f * beamH + .018f}, {2 * track + 1.8f, .2f, .025f});
            for (float s : ends) {
                r.of(black).box({s * (track + .85f), y, beamZ + 1.05f}, {.22f, .3f, .34f}, .04f);
                r.beam({s * (track + 1.02f), y, beamZ + .7f}, {s * (track + 1.02f), y, beamZ + 1.3f}, .1f, .3f);
            }
            // Fleet number boards stand on the guardrail, clear of the walkway.
            auto board = trim.in(facing({t * -6.5f, t * (beamY + 1.25f), beamZ + .93f}, Y * t));
            board.box({0, 0, 0}, {3.5f, 1.05f, .05f}, .01f);
            board.of(dark).in(Z * .028f).print("RTG 17", .6f);
            board.in(Vec3{-13, 0, 0}).box({0, 0, 0}, {2.9f, .6f, .05f}, .01f);
            board.of(dark).in(Vec3{-13, 0, .028f}).print("SWL 41 T", .35f);
        }
        for (float s : ends) {
            auto n = trim.of(dark).as(marks);
            for (float t : ends)
                for (int k = 0; k < 5; k++)
                    n.of(k % 2 ? dark : yellow).in(facing({s * track, t * (post + .345f), 3.1f + .3f * k}, Y * t, Z)).flat({{-.4f, -.15f}, {.4f, -.15f}, {.4f, .15f}, {-.4f, .15f}});
        }
    }

    void machinery() {
        // Generator canopy on the lane-side sill.
        auto g = make("Generator canopy", power, white);
        float x = track + .95f, z = sill + .75f, h = 2.05f;
        g.of(hull).box({x, 0, z - .1f}, {1.9f, 4.9f, .2f}, .02f);
        for (float y : {-2.1f, 0.f, 2.1f}) g.of(hull).in(facing({x + .02f, y, z - .2f}, Y)).plate({{-.8f, 0}, {-.8f, -.7f}, {.85f, 0}}, .06f);
        g.box({x, 0, z + .5f * h}, {1.6f, 4.6f, h}, .06f);
        g.of(hull).box({x, 0, z + h + .02f}, {1.7f, 4.7f, .07f}, .02f);
        for (int i = 0; i < 4; i++) {
            float y = -1.68f + 1.12f * i;
            auto d = g.in(facing({x + .805f, y, z + .5f * h}, X));
            d.box({}, {1.04f, h - .22f, .03f}, .01f);
            for (int k = 0; k < 9; k++) d.of(dark).box({0, .1f + .085f * k, .015f}, {.8f, .035f, .012f});
            for (int k = 0; k < 9; k++) d.shade(-.2f).in(at(0, .135f + .085f * k, .025f) * Mat4::rotation_x(.6f)).box({}, {.84f, .06f, .008f});
            d.of(steel).box({.42f, -.35f, .03f}, {.05f, .2f, .03f}, .006f);
            for (float q : {-.7f, .7f}) d.of(steel).tube({-.53f, q - .06f, .02f}, {-.53f, q + .06f, .02f}, .016f, 6);
        }
        auto rad = g.in(facing({x, 2.305f, z + 1.05f}, Y));
        rad.of(dark).box({}, {1.25f, 1.5f, .02f});
        for (int k = 0; k < 15; k++) rad.of(grate).box({0, -.7f + .1f * k, .02f}, {1.25f, .025f, .02f});
        rad.beam({-.65f, -.78f, .02f}, {-.65f, .78f, .02f}, .06f, .06f), rad.beam({.65f, -.78f, .02f}, {.65f, .78f, .02f}, .06f, .06f);
        g.of(rust).pipe(fillet({{x - .2f, -1.5f, z + h}, {x - .2f, -1.5f, z + h + .95f}, {x + .15f, -1.5f, z + h + 1.2f}}, .25f), .085f, 12);
        g.of(grate).tube({x - .2f, -1.5f, z + h + .12f}, {x - .2f, -1.5f, z + h + .7f}, .17f, 16);
        g.of(grate).box({x + .1f, .7f, z + h + .16f}, {.9f, 1.2f, .22f}, .03f);
        g.of(hull).box({x, -2.f, z - .55f}, {1.1f, 1.3f, .65f}, .08f);
        // Switchgear cabin opposite.
        auto e = make("Electrical house", power, white);
        float w = -track - .95f;
        e.of(hull).box({w, 0, z - .1f}, {1.9f, 4.9f, .2f}, .02f);
        for (float y : {-2.1f, 0.f, 2.1f}) e.of(hull).in(facing({w - .02f, y, z - .2f}, -Y)).plate({{-.8f, 0}, {-.8f, -.7f}, {.85f, 0}}, .06f);
        e.box({w, .1f, z + 1.15f}, {1.55f, 4.2f, 2.3f}, .05f);
        for (int i = 0; i < 4; i++) {
            auto d = e.in(facing({w - .78f, -1.45f + 1.03f * i, z + 1.1f}, -X));
            d.box({}, {.98f, 2.05f, .03f}, .01f);
            d.of(steel).box({.38f, 0, .03f}, {.05f, .26f, .04f}, .006f);
            d.of(yellow).in(Vec3{0, .5f, .017f}).flat({{-.12f, -.1f}, {.12f, -.1f}, {0, .11f}});
        }
        for (float y : {-1.2f, .9f}) {
            e.box({w, y + .1f, z + 2.55f}, {1.f, .9f, .5f}, .04f);
            e.of(dark).tube({w, y + .1f, z + 2.8f}, {w, y + .1f, z + 2.83f}, .32f, 24);
            for (int k = 0; k < 4; k++) e.of(grate).tube({w, y + .1f, z + 2.84f}, Vec3{w, y + .1f, z + 2.84f} + Vec3{std::cos(k * kHalfPi), std::sin(k * kHalfPi), 0} * .33f, .01f, 4);
        }
        e.of(grate).pipe(fillet({{w + .5f, 2.2f, z + 1.6f}, {w + .5f, 2.7f, z + 1.6f}, {-track - .5f, 2.75f, z + 1.8f}, {-track - .5f, 2.7f, beamZ - .3f}}, .3f), .06f, 8);
    }

    void platforms() {
        auto w = make("Ladders and decks", access, yellow);
        for (float s : ends) {
            float x = s * (track + 1.9f);
            w.rail({{x, -2.4f, sill + .75f}, {x, 2.4f, sill + .75f}}, 1.05f, 1.2f);
        }
        // Caged access up the leg to the trolley deck.
        Vec3 o{track + .45f, -post - .1f, sill + .7f};
        w.ladder(o + X * .12f, X, 3.9f, false);
        w.ladder({track + .56f, -beamY - .28f, 7.1f}, X, beamZ - 6.4f);
        w.of(grate).box({track + .75f, -post - .1f, 7.05f}, {1.1f, 1.5f, .05f});
        w.rail({{track + .3f, -post - .8f, 7.08f}, {track + 1.28f, -post - .8f, 7.08f}, {track + 1.28f, -post + .62f, 7.08f}, {track + .4f, -post + .62f, 7.08f}});
        w.ladder({track + .45f, -post - 1.f, .55f}, X, 2.4f, false);
        for (float t : ends) {
            float y = t * (beamY + .82f);
            w.walk({-track - 1.1f, y, beamZ + .35f}, {track + 1.1f, y, beamZ + .35f}, .75f, grate, t > 0 ? 1 : 2);
            for (float x = -track; x <= track + .1f; x += 2.35f) w.of(hull).beam({x, t * (beamY + .34f), beamZ - .15f}, {x, t * (beamY + 1.15f), beamZ + .24f}, .06f, .09f);
        }
        for (float s : ends) w.walk({s * (track + .85f), -s * (beamY + .4f), beamZ + .35f}, {s * (track + .85f), s * (beamY + .4f), beamZ + .35f}, .7f, grate, 2);
        std::vector<Mat4> lamps;
        for (float t : ends)
            for (float x : {-7.5f, 0.f, 8.6f}) lamps.push_back(at(x, t * (beamY + .1f), beamZ - .74f) * Mat4::rotation_x(t * .25f));
        place(proto("Floodlight", access, grate, [&](Rig p) {
                  p.box({0, 0, -.06f}, {.08f, .08f, .16f});
                  p.box({0, 0, -.22f}, {.6f, .46f, .18f}, .03f);
                  p.of(lens).box({0, 0, -.31f}, {.52f, .38f, .02f});
              }), lamps);
        for (float s : ends) {
            w.of(red).tube({s * (track + .7f), beamY, beamZ + .7f}, {s * (track + .7f), beamY, beamZ + 2.2f}, .03f, 6);
            w.of(red).cone({s * (track + .7f), beamY, beamZ + 2.15f}, {s * (track + .7f), beamY, beamZ + 2.4f}, .09f, .07f, 12);
        }
    }

    void hoist(float z) {
        constexpr float deck = beamZ + .5f * beamH + .62f;
        auto t = make("Trolley", winch, hull);
        auto T = t.in(Vec3{trolley, 0, deck});
        for (float s : ends) {
            T.beam({-2.5f, s * beamY, -.12f}, {2.9f, s * beamY, -.12f}, .34f, .5f);
            T.beam({s * 1.95f, -beamY, 0}, {s * 1.95f, beamY, 0}, .3f, .44f);
            for (float u : ends) {
                T.of(steel).tube({u * 2.0f, s * beamY - .07f, -.27f}, {u * 2.0f, s * beamY + .07f, -.27f}, .24f, 22);
                for (float k : {-.07f, .07f}) T.of(steel).tube({u * .52f, s * 1.62f + k - .03f, .15f}, {u * .52f, s * 1.62f + k + .03f, .15f}, .3f, 24);
                T.box({u * .52f, s * 1.62f, .02f}, {.12f, .42f, .4f}, .02f);
            }
            T.beam({-1.95f, s * 1.62f, -.02f}, {1.95f, s * 1.62f, -.02f}, .2f, .3f);
        }
        T.of(grate).box({-1.2f, 0, .235f}, {1.5f, 2 * beamY, .04f});
        T.of(grate).box({1.75f, 0, .235f}, {1.4f, 2 * beamY, .04f});
        // Grooved drum, reducer and motor.
        T.of(grate).cone({-1.35f, -1.15f, .78f}, {-1.35f, 1.15f, .78f}, .36f, .36f, 32);
        for (int i = 0; i < 26; i++) T.of(rope).cone({-1.35f, -1.05f + .081f * i, .78f}, {-1.35f, -1.05f + .081f * i + .05f, .78f}, .375f, .375f, 24);
        for (float s : ends) T.of(yellow).tube({-1.35f, s * 1.18f - .03f, .78f}, {-1.35f, s * 1.18f + .03f, .78f}, .48f, 28), T.box({-1.35f, s * 1.34f, .5f}, {.5f, .16f, .6f}, .03f);
        T.of(white).box({-1.2f, 1.85f, .75f}, {1.1f, .7f, .95f}, .06f);
        T.of(white).tube({-.65f, 1.85f, .72f}, {.5f, 1.85f, .72f}, .3f, 24);
        for (int i = 0; i < 10; i++) T.of(white).shade(-.2f).tube({-.5f + .09f * i, 1.85f, .72f}, {-.48f + .09f * i, 1.85f, .72f}, .325f, 24);
        T.of(white).box({1.8f, -1.6f, .78f}, {.8f, 1.7f, 1.05f}, .05f);
        T.of(grate).box({1.8f, 1.5f, .6f}, {.7f, .9f, .7f}, .05f);
        T.as(access).of(yellow).rail({{-2.45f, -beamY, .25f}, {2.85f, -beamY, .25f}, {2.85f, beamY, .25f}, {-2.45f, beamY, .25f}, {-2.45f, -beamY, .25f}}, 1.1f, 1.3f);

        // Cab hangs inside the girders on the lane side, looking down at the load.
        auto c = make("Operator cab", cab, white);
        float cx = trolley + 3.25f, top = beamZ - .95f;
        for (float s : ends)
            for (float u : ends) c.of(hull).beam({cx + s * .8f - .5f, u * .8f, deck - .1f}, {cx + s * .8f, u * .8f, top}, .13f, .13f);
        T.of(hull).beam({2.8f, -.8f, -.05f}, {4.1f, -.8f, -.05f}, .16f, .22f), T.of(hull).beam({2.8f, .8f, -.05f}, {4.1f, .8f, -.05f}, .16f, .22f);
        cabin(c.in(at(cx, 0, top) * Mat4::rotation_z(kHalfPi)), white, dark, glass, {.95f, 1.15f, 1.1f});
        c.of(grate).box({cx + .1f, 0, top + .16f}, {1.f, .8f, .3f}, .04f);

        Mat4 load = Mat4::translation({trolley, 0, deck}) * Mat4::rotation_x(sway) * at(0, 0, z - deck) * Mat4::rotation_z(kHalfPi + .5f * sway);
        spreader(make("Spreader", lift, yellow, load), yellow, steel, black);
        box40(make("Lifted container", cargo, white, load * at(0, 0, -2.896f)), boxes[1], steel, dark);

        CurveSet w;
        w.name = "Hoist ropes and festoon";
        w.type = CurveSet::CurveType::RoundBSpline;
        w.material = rope;
        w.part = ropes;
        auto wire = [&](Path p, float r) { w.add_strand(p, std::vector<float>(p.size(), r)); };
        for (float s : ends)
            for (float u : ends)
                for (float k : {-.07f, .07f})
                    for (float e : ends) wire(sag({trolley + u * .52f + e * .28f, s * 1.62f + k, deck + .15f}, load.transform_point({s * 1.55f + .5f * k, -u * .52f - e * .34f, 1.5f}), 0, 3), .014f);
        // Festoon loops gather toward the trolley side of the girder.
        float a = -track + .4f, b = trolley - 1.6f;
        int n = 11;
        for (int i = 0; i < n; i++) {
            Vec3 p{lerpf(a, b, float(i) / n), beamY + .62f, beamZ + .12f}, q{lerpf(a, b, float(i + 1) / n), beamY + .62f, beamZ + .12f};
            for (float k : {0.f, .05f}) wire(sag(p + Y * k, q + Y * k, 1.05f, 12), .02f);
        }
        out.curves.push_back(std::move(w));
        auto f = make("Festoon track", ropes, grate);
        f.iron({-track, beamY + .62f, beamZ + .2f}, {track, beamY + .62f, beamZ + .2f}, .08f, .11f);
        for (int i = 0; i <= n; i++) f.box({lerpf(a, b, float(i) / n), beamY + .62f, beamZ + .13f}, {.14f, .1f, .08f}, .01f);
    }

    void stacks() {
        std::vector<std::vector<Mat4>> at40(boxes.size());
        std::vector<uint32_t> id;
        for (auto &b : boxes) id.push_back(proto(("Container " + b.line).c_str(), cargo, b.skin, [&](Rig p) { box40(p, b, steel, dark); }));
        for (int bay = 0; bay < 2; bay++)
            for (int i = 0; i < 6; i++) {
                Rng g(seed.child("slot", bay * 8 + i));
                bool under = bay == 0 && i == stowed;
                int tiers = under ? 2 : bay ? g.range_int(2, 4) : std::array{4, 3, 2, 3, 4, 2}[i];
                for (int k = 0; k < tiers; k++) {
                    float jx = g.range(-.035f, .035f), jy = g.range(-.05f, .05f), jr = g.range(-.0025f, .0025f);
                    float flip = g.chance(.25f) ? -kHalfPi : kHalfPi;
                    int hue = g.range_int(0, int(boxes.size()) - 1);
                    at40[hue].push_back(at(row0 + i * pitch + jx, -13.1f * bay + jy, .008f + 2.9f * k) * Mat4::rotation_z(flip + jr));
                }
            }
        at40[2].push_back(at(8.7f, -1.1f, 1.42f) * Mat4::rotation_z(-kHalfPi));
        place(proto("Terminal tractor", trucks, white, [&](Rig p) { tractor(p, red, black, dark, grate, amber); }), {at(8.7f, -1.f, 0) * Mat4::rotation_z(kHalfPi)});
        for (size_t i = 0; i < boxes.size(); i++)
            if (!at40[i].empty()) place(id[i], at40[i]);
    }

    void corrosion() {
        auto r = make("Coating breakdown", frame, rust);
        for (int i = 0; i < int(130 * wear); i++) {
            Rng g(seed.child("scab", i));
            float s = g.chance(.5f) ? 1.f : -1.f, t = g.chance(.5f) ? 1.f : -1.f, e = g.chance(.5f) ? 1.f : -1.f;
            float size = g.range(.012f, .05f), run = g.range(.06f, .5f), u = g.range(-.3f, .3f);
            float z = 3.f + 11 * std::pow(g.uniform(), 1.7f), k = (z - sill - .65f) / (beamZ - .5f * beamH - sill - .65f);
            if (g.chance(.6f)) {
                r.in(facing({s * track + u, lerpf(post, beamY, k) * t + e * (.33f + .0165f * k + .006f), z}, Y * e)).scab(g, size, run);
            } else {
                float x = g.range(-track, track), h = g.range(-.2f, .62f);
                r.in(facing({x, t * beamY + e * .368f, beamZ + h}, Y * e)).scab(g, size, run);
            }
        }
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out.asset_name = "rubber_tired_gantry_rtg";
    out.category = "structure.maritime";
    out.meshes.reserve(64); // Rigs keep pointers into this list while they build.
    float wear = saturate(env.weathering * (.55f + .7f * env.age));
    int slot = std::clamp(int(params.get_float("trolley_row", 2)), 0, 5);
    Rtg c{out, seed, env, wear, row0 + slot * pitch + .06f, deg_to_rad(.6f + 6 * saturate(env.wind_damage)), slot};
    c.materials(params.get_string("color", "orange"));
    c.yard();
    c.bogies();
    c.portal();
    c.machinery();
    c.platforms();
    c.hoist(clampf(params.get_float("hoist", 11.6f), 8.8f, 12.6f));
    c.stacks();
    c.corrosion();
    weather(out, seed.child("weather"), wear);
    c.hardstand();

    CutoutVolume pad;
    pad.center = {0, 0, 0};
    pad.half_extents = {yardX + 6, yardY + 6, 2};
    pad.target_z = -.02f;
    pad.blend_width = 9;
    pad.surface_material = c.asphalt;
    out.cutouts = {pad};
    auto &h = out.terrain_hint;
    h.patch_radius = 700;
    h.slope_deg = 0;
    h.relief_amplitude = .03f;
    h.ground_material = h.accent_material = c.asphalt;
    h.accent_radius = 0;
    h.scatter_grass = false;
    h.preferred_camera_dist = 30;
    h.preferred_target_z = 8.5f;
    out.estimated_mass_kg = 1.36e5;
    geom_ops::populate_surface_attrs(out);
    out.bounds = geom_ops::compute_asset_bounds(out);
    return true;
}

} // namespace

SIERRA_DEFINE_ASSET("rubber_tired_gantry_rtg", "structure.maritime",
                    "Rubber-tyred container yard gantry spanning six rows and a truck lane with a 40 ft box on the hook", generate)
